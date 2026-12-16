// @gelatin/engine/gpu/ssss — Lazy Stencil-Masked Skin-Only Depth-Equal Jimenez (2015) Separable SSS
// Zero bytes in eager @gelatin/engine/gpu boot bundle; zero passes, zero VRAM, & zero opaque-pipeline changes when `ssss` is off!
// Architecture (`#714`):
//   1. `hdr-opaque` runs unchanged (1 color target, intact GPURenderBundles), writing `stencil = 1` on `ssss: true` skin meshes.
//   2. Pass 1 (`ssss-diffuse-prepass`): skin-only `depthCompare: 'equal'` (1x) / `'greater-equal'` (MSAA) pass outputs
//      diffuse irradiance `D = max(total - specular, 0)` into `rt.ssssDiff` (`rgba16float`, `.a = 1` on skin, `0` elsewhere).
//   3. Pass 2 (`ssss-blur-h`): 9-tap Jimenez bilateral depth + skin-mask horizontal blur (`stencil == 1`, `rt.ssssDiff -> rt.ssssTmp`).
//   4. Pass 3 (`ssss-blur-v-composite`): 9-tap vertical blur + additive delta `(blur(D) - D) * strength` onto `rt.h` (`stencil == 1`),
//      yielding `rt.h = mix(D, blur(D), strength) + S` with crisp unblurred specular `S` and 0 writes to `stencil == 0` pixels!
import { traitBits, traitConstants } from './pbr-include.mjs';
import { VB_PRESKIN } from './pre-skin.mjs';

const KHR_EXT_BIT = traitBits({ KHR_EXT: true });
const LIGHT_EXT_BIT = traitBits({ LIGHT_EXT: true });
const TRIM_FS_RE = /^fs_(pbr|sky|meshlet|glass|wboit_accum|shadow_catcher)/;
const SKIN_TO_BASE = { pSO: 'pO', pSOCW: 'pOCW', pSC: 'pC', pSD: 'pD', pSCCW: 'pCCW', pSDCW: 'pDCW' };

const SSSS_DECL = 'var<private> g4_spAcc:vec3f;var<private> g4_lastSp:vec3f;';

// Shared 9-tap Jimenez (2015) normalized RGB separable skin diffusion kernel (bilateral depth + `.a >= 0.5` skin mask)
const SSSS_COMMON_WGSL = `struct SsssParams{
  dirRadius:vec4f,  // xy = blur axis (1,0) or (0,1), z = worldRadius (m), w = strength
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
const OFF4=array<f32,4>(0.12,0.30,0.62,1.00);
const W0=vec3f(0.233,0.455,0.649);
const W4=array<vec3f,4>(
  vec3f(0.052,0.168,0.162),
  vec3f(0.064,0.094,0.012),
  vec3f(0.118,0.008,0.0015),
  vec3f(0.1495,0.0025,0.0),
);
fn evalJimenez(uv:vec2f)->vec4f{
  let c0=textureSampleLevel(srcTex,ssssSmp,uv,0.0);
  if(c0.a<0.5){return c0;}
  let radScale=clamp(c0.a-1.0,0.0,4.0);
  if(radScale<=0.001){return c0;}
  let dim=vec2f(textureDimensions(depthTex));
  let px0=vec2i(clamp(uv*dim,vec2f(0.0),dim-vec2f(1.0)));
  let d0=linDepth(textureLoad(depthTex,px0,0));
  let radius=u_ssss.dirRadius.z*radScale;
  let uvRad=clamp((radius*u_ssss.projParams.z)/max(d0,0.08),0.001,0.055);
  let stepUv=u_ssss.dirRadius.xy*vec2f(uvRad/max(u_ssss.projParams.w,0.1),uvRad)*u_ssss.vpParams.xy;
  let falloff=u_ssss.vpParams.z;
  var sum=c0.rgb*W0;
  var wSum=W0;
  let uvMax=u_ssss.vpParams.xy-vec2f(0.5)/max(dim,vec2f(1.0));
  for(var k=0u;k<4u;k=k+1u){
    let o=stepUv*OFF4[k];
    let wk=W4[k];
    for(var s=-1;s<=1;s=s+2){
      let suv=clamp(uv+o*f32(s),vec2f(0.0),uvMax);
      let sc=textureSampleLevel(srcTex,ssssSmp,suv,0.0);
      if(sc.a>=1.001){
        let spx=vec2i(clamp(suv*dim,vec2f(0.0),dim-vec2f(1.0)));
        let ds=linDepth(textureLoad(depthTex,spx,0));
        let dz=abs(d0-ds);
        let bw=exp(-dz*dz*falloff);
        let tw=wk*bw;
        sum+=sc.rgb*tw;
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
  let orig=textureSampleLevel(origTex,ssssSmp,uv,0.0);
  if(orig.a<0.5){return vec4f(0.0);}
  let radScale=clamp(orig.a-1.0,0.0,4.0);
  if(radScale<=0.001){return vec4f(0.0);}
  let blurred=evalJimenez(uv).rgb;
  let strength=clamp(u_ssss.dirRadius.w*min(radScale,1.0),0.0,1.0);
  return vec4f((blurred-orig.rgb)*strength,0.0);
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
    'sm+=(bs*(1.0-fc)+vec3f(cSp))*bc[i].rgb*pw;}return sm;}',
    'sm+=(bs*(1.0-fc)+vec3f(cSp))*bc[i].rgb*pw;g4_spAcc+=(sp*(1.0-fc)+vec3f(cSp))*bc[i].rgb*pw;}return sm;}',
  );
  out = out.replace(
    'var o=vec3f(0.0);let nl=max(nlRaw,0.0);',
    'var o=vec3f(0.0);var oSp=vec3f(0.0);let nl=max(nlRaw,0.0);',
  );
  out = out.replace(
    'var ly=((vec3f(1.0)-F)*bp.dA+sp)*nl;',
    'var ly=((vec3f(1.0)-F)*bp.dA+sp)*nl;var spL=sp*nl;',
  );
  out = out.replace(
    'if(G4_KHR_EXT&&bp.shM>0.001){ly=ly*(1.0-bp.shM*max(eSh(bp.nv,bp.shR),eSh(nl,bp.shR)))+bp.shC*(dCh(bp.shR,nh)*vSh(bp.nv,nl)*nl);}',
    'if(G4_KHR_EXT&&bp.shM>0.001){let sAtt=1.0-bp.shM*max(eSh(bp.nv,bp.shR),eSh(nl,bp.shR));let sTerm=bp.shC*(dCh(bp.shR,nh)*vSh(bp.nv,nl)*nl);ly=ly*sAtt+sTerm;spL=spL*sAtt+sTerm;}',
  );
  out = out.replace(
    'if((G4_KHR_EXT||g4_fShOn)&&bp.shM>0.001){ly=ly*(1.0-bp.shM*max(eSh(bp.nv,bp.shR),eSh(nl,bp.shR)))+bp.shC*(dCh(bp.shR,nh)*vSh(bp.nv,nl)*nl);}',
    'if((G4_KHR_EXT||g4_fShOn)&&bp.shM>0.001){let sAtt=1.0-bp.shM*max(eSh(bp.nv,bp.shR),eSh(nl,bp.shR));let sTerm=bp.shC*(dCh(bp.shR,nh)*vSh(bp.nv,nl)*nl);ly=ly*sAtt+sTerm;spL=spL*sAtt+sTerm;}',
  );
  out = out.replace(
    'if(G4_COAT&&bp.cc>0.005){let fc=(0.04+0.96*x5)*bp.cc;ly=ly*(1.0-fc)+vec3f(fc*ggxDV(nh,nl,bp.nv,bp.ca2,bp.nC)*nl);}o+=ly;}',
    'if(G4_COAT&&bp.cc>0.005){let fc=(0.04+0.96*x5)*bp.cc;let cTerm=vec3f(fc*ggxDV(nh,nl,bp.nv,bp.ca2,bp.nC)*nl);ly=ly*(1.0-fc)+cTerm;spL=spL*(1.0-fc)+cTerm;}o+=ly;oSp+=spL;}',
  );
  out = out.replace(
    'if(G4_SSS&&bp.ss>0.005){o+=bp.al*(bp.ss*(max((nlRaw+0.55)/1.55,0.0)*0.25+pow(max(dot(V,-L),0.0),3.0)*0.65)*INV_PI*(1.0-bp.mt));}return o;}',
    'if(G4_SSS&&bp.ss>0.005){o+=bp.al*(bp.ss*(max((nlRaw+0.55)/1.55,0.0)*0.25+pow(max(dot(V,-L),0.0),3.0)*0.65)*INV_PI*(1.0-bp.mt));}g4_lastSp=oSp;return o;}',
  );
  out = out.replace(
    'if(true&&bp.ss>0.005){o+=bp.al*(bp.ss*(max((nlRaw+0.55)/1.55,0.0)*0.25+pow(max(dot(V,-L),0.0),3.0)*0.65)*INV_PI*(1.0-bp.mt));}return o;}',
    'if(true&&bp.ss>0.005){o+=bp.al*(bp.ss*(max((nlRaw+0.55)/1.55,0.0)*0.25+pow(max(dot(V,-L),0.0),3.0)*0.65)*INV_PI*(1.0-bp.mt));}g4_lastSp=oSp;return o;}',
  );
  out = out.replace(
    'return evalBrdfFast(N,T,B,V,L,dot(N,L),bp)*(lt.colorPower.rgb*at);}',
    'let liIrr=lt.colorPower.rgb*at;let brOut=evalBrdfFast(N,T,B,V,L,dot(N,L),bp);g4_spAcc+=g4_lastSp*liIrr;return brOut*liIrr;}',
  );
  out = out.replace(
    'return evalBrdfFast(N,T,B,V,L,dot(N,L),bp)*(lt.colorPower.rgb*at*cM);}',
    'let liIrr=lt.colorPower.rgb*at*cM;let brOut=evalBrdfFast(N,T,B,V,L,dot(N,L),bp);g4_spAcc+=g4_lastSp*liIrr;return brOut*liIrr;}',
  );
  out = out.replace(
    'let wp=i.worldPos;var al=alIn;var rg=clamp(rgIn,0.03,0.98);var cc=ccIn;var cr=crIn;',
    'g4_spAcc=vec3f(0.0);g4_lastSp=vec3f(0.0);let wp=i.worldPos;var al=alIn;var rg=clamp(rgIn,0.03,0.98);var cc=ccIn;var cr=crIn;',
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
    'indRd+=envSp(R,rg,clamp(rg*rg*1.15,0.0,1.0),uE)*fE*aSo;',
    'let iSp0=envSp(R,rg,clamp(rg*rg*1.15,0.0,1.0),uE)*fE*aSo;indRd+=iSp0;g4_spAcc+=iSp0;',
  );
  out = out.replace(
    'if(G4_KHR_EXT&&shM>0.001){let ev=eSh(nv,shR);indRd=indRd*(1.0-shM*ev)+shC*ev*envSp(R,max(shR,0.5),0.85,uE)*aSo;}',
    'if(G4_KHR_EXT&&shM>0.001){let ev=eSh(nv,shR);let iSh=shC*ev*envSp(R,max(shR,0.5),0.85,uE)*aSo;indRd=indRd*(1.0-shM*ev)+iSh;g4_spAcc=g4_spAcc*(1.0-shM*ev)+iSh;}',
  );
  out = out.replace(
    'if((G4_KHR_EXT||g4_fShOn)&&shM>0.001){let ev=eSh(nv,shR);indRd=indRd*(1.0-shM*ev)+shC*ev*envSp(R,max(shR,0.5),0.85,uE)*aSo;}',
    'if((G4_KHR_EXT||g4_fShOn)&&shM>0.001){let ev=eSh(nv,shR);let iSh=shC*ev*envSp(R,max(shR,0.5),0.85,uE)*aSo;indRd=indRd*(1.0-shM*ev)+iSh;g4_spAcc=g4_spAcc*(1.0-shM*ev)+iSh;}',
  );
  out = out.replace(
    'if(G4_COAT&&cc>0.005){let ccF=fSch(nv,vec3f(0.04)).r*cc;indRd*=(1.0-ccF);let cb=envBrdfAB(cr,nv);indRd+=envSp(reflect(-V,N),cr,cr*cr,uE)*((vec3f(0.04)*cb.x+vec3f(cb.y))*(vec3f(1.0)+vec3f(0.04)*(1.0/max(cb.x+cb.y,0.05)-1.0)))*(cc*aSo);}',
    'if(G4_COAT&&cc>0.005){let ccF=fSch(nv,vec3f(0.04)).r*cc;indRd*=(1.0-ccF);g4_spAcc*=(1.0-ccF);let cb=envBrdfAB(cr,nv);let iCc=envSp(reflect(-V,N),cr,cr*cr,uE)*((vec3f(0.04)*cb.x+vec3f(cb.y))*(vec3f(1.0)+vec3f(0.04)*(1.0/max(cb.x+cb.y,0.05)-1.0)))*(cc*aSo);indRd+=iCc;g4_spAcc+=iCc;}',
  );
  const hasFieldSss = code.includes('fo.sss');
  const alphaExpr = hasFieldSss ? '1.0+clamp(ss,0.0,4.0)' : '1.0+select(1.0,clamp(ss,0.0,4.0),ss>0.001)';
  out = out.replace(
    'return vec4f(max(rd,vec3f(0.0)),select(indShare,floor(indShare*15.0+0.5)*2.0+sW,u_frame.postParams.x>0.001));}',
    `let totOut=max(rd,vec3f(0.0));g4_spAcc=clamp(g4_spAcc,vec3f(0.0),totOut);return vec4f(max(totOut-g4_spAcc,vec3f(0.0)),${alphaExpr});}`,
  );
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
    this._pipesRef = null;
    this.executions = 0;
  }

  /** Build/cache a 1x skin-only diffuse-irradiance pipeline (`depthCompare: equal` at 1x, `greater-equal` for resolved MSAA). */
  getDiffPipe(pipes, pipeKey, look, usePreSkin, depthCmp) {
    if (!pipes) return null;
    if (pipes !== this._pipesRef) { this._pipesRef = pipes; this._diffPipes.clear(); }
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
    if (!baseKey) return null;
    const fn = pipes.described[baseKey];
    if (!fn) { pipes.start([baseKey]); return null; }
    const eff = pipes._effTraits ? pipes._effTraits(baseKey, pipes.traits) : pipes.traits;
    const key = `${baseKey}:${eff}:${+usePreSkin}:${depthCmp}:${+Boolean(pipes._sunVisActive)}`;
    let p = this._diffPipes.get(key);
    if (p) return p;

    const base = pipes._desc ? pipes._desc(fn, eff) : fn();
    const rawCode = base._code ?? base.fragment?.module?.code ?? fn.code;
    if (!rawCode) return null;
    const diffCode = injectSsssDiffWgsl(rawCode);
    const mod = pipes._mod(diffCode);
    const ep = base.fragment?.entryPoint;
    const canTrim = eff >= 0 && ep && TRIM_FS_RE.test(ep);
    const vertConst = /^vs_pbr/.test(base.vertex?.entryPoint) && eff >= 0 ? { G4_KHR_EXT: (eff & KHR_EXT_BIT) ? 1 : 0 } : undefined;
    const fragConst = canTrim ? traitConstants(eff) : base.fragment?.constants;
    const stWrite = { compare: 'always', failOp: 'keep', depthFailOp: 'keep', passOp: 'replace' };
    p = this.device.createRenderPipeline({
      ...base,
      label: `ssss-diff:${baseKey}`,
      vertex: {
        ...base.vertex,
        module: mod,
        ...(usePreSkin ? { buffers: VB_PRESKIN } : null),
        ...(vertConst ? { constants: vertConst } : null),
      },
      fragment: {
        ...base.fragment,
        module: mod,
        targets: [{ format: 'rgba16float' }],
        ...(fragConst ? { constants: fragConst } : null),
      },
      depthStencil: {
        format: 'depth24plus-stencil8',
        depthWriteEnabled: false,
        depthCompare: depthCmp,
        stencilFront: stWrite,
        stencilBack: stWrite,
        stencilReadMask: 0xff,
        stencilWriteMask: 1,
      },
      multisample: { count: 1 },
    });
    this._diffPipes.set(key, p);
    return p;
  }

  /** Run skin-only diffuse prepass (`depthCompare: equal`) -> H blur -> V blur + additive delta composite onto `rt.h` (`stencil == 1`). */
  execute(enc, r, { colorView, diffView, tmpView, depthView, stencilDepthView, width, height, drsW, drsH, msaa = 1, layerMask = 1 }) {
    const w = r._world, lists = w?.lists, pipes = r._pipes, bg = r._bg;
    if (!colorView || !diffView || !tmpView || !depthView || !stencilDepthView || !lists?.main?.length || !pipes) return 0;

    // Collect only visible opaque skin items matching layerMask
    const skinItems = [];
    let radius = 0.015, strength = 0;
    const filterL = Boolean(w.hasCustomLayers || layerMask !== 1);
    for (let i = 0; i < lists.main.length; i++) {
      const it = lists.main[i];
      if (!it.n || (filterL && (((it.layerMask ?? 1) & layerMask) === 0))) continue;
      if (it.n === 1 && it.r?.visible === false) continue;
      const look = it.r?.material?.look;
      if (!look?.ssss) continue;
      skinItems.push(it);
      if (look.ssssRadius > radius) radius = look.ssssRadius;
      if (look.ssssStrength > strength) strength = look.ssssStrength;
    }
    if (!skinItems.length) return 0;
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

    // Pass 1: Skin-only depth-equal diffuse prepass -> rt.ssssDiff AND hardware-exact stencil=1 write (occluders fail depthCompare & stay stencil=0!)
    const preSkin = r._preSkinActive ? r._preSkin : null;
    const g3Bg = r._getGroup3Bg ? r._getGroup3Bg() : (bg.lightExt && (pipes.traits & LIGHT_EXT_BIT) ? bg.lightExt : null);
    const depthCmp = msaa > 1 ? 'greater-equal' : 'equal';
    const keepUserSt = (r._opaqueStencilMask & ~1) !== 0;
    const dp = enc.beginRenderPass({
      label: 'ssss-diffuse-prepass',
      colorAttachments: [{ view: diffView, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }],
      depthStencilAttachment: {
        view: stencilDepthView, depthReadOnly: true,
        stencilClearValue: 0, stencilLoadOp: keepUserSt ? 'load' : 'clear', stencilStoreOp: 'store',
      },
    });
    applyVp(dp);
    dp.setBindGroup(0, bg.mainScene);
    dp.setStencilReference(1);
    let calls = 0;
    for (let i = 0; i < skinItems.length; i++) {
      const it = skinItems[i], look = it.r?.material?.look;
      const usePs = Boolean(preSkin?.outCur && it.sk);
      const pipe = this.getDiffPipe(pipes, it.pipe, look, usePs, depthCmp);
      if (!pipe) continue;
      const fmt = it.mesh.indexFormat ?? 'uint32';
      dp.setIndexBuffer(fmt === 'uint16' ? w.indexBuffer16 : w.indexBuffer, fmt);
      dp.setPipeline(pipe);
      if (it.uniforms) dp.setBindGroup(2, it.uniforms);
      else if (g3Bg && bg.empty) dp.setBindGroup(2, bg.empty);
      if (g3Bg) dp.setBindGroup(3, g3Bg);
      if (usePs) {
        dp.setBindGroup(1, bg.mi);
        dp.setVertexBuffer(1, w.vertexBuffer, it.mesh.baseVertex * 48);
        dp.setVertexBuffer(2, w.extraBuffer, it.mesh.baseVertex * 16);
        const recs = it.r?.group && !it.r.group.single ? it.r.group.records : [it.r];
        for (let k = 0; k < recs.length; k++) {
          const rec = recs[k];
          if (!rec || rec.visible === false || rec.slot < 0) continue;
          const off = rec.preSkinOffset ?? rec.parent?.preSkinOffset;
          if (off == null) continue;
          dp.setVertexBuffer(0, preSkin.outCur, off * 48);
          dp.drawIndexed(it.mesh.count, 1, it.mesh.firstIndex, 0, rec.slot);
          calls++;
        }
      } else {
        dp.setVertexBuffer(0, w.vertexBuffer);
        if (it.sk) {
          dp.setVertexBuffer(1, w.skinBuffer);
          dp.setVertexBuffer(2, w.extraBuffer);
          dp.setBindGroup(1, it.crowdSkin ? w.crowdSkinGroup : it.r.skinGroup);
        } else {
          dp.setVertexBuffer(1, w.extraBuffer);
          dp.setBindGroup(1, bg.mi);
        }
        dp.drawIndexed(it.mesh.count, it.n, it.mesh.firstIndex, it.mesh.baseVertex, it.first);
        calls++;
      }
    }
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
    this.uniBufH = this.uniBufV = null;
  }
}
