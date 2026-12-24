// Lazy async on-demand GPU stats replay, custom field WGSL, cutout shadow/pick & VisBuffer mount (`0 KB` in eager `@gelatin/engine/meshlet`).
import { warnOnce } from '../core/index.mjs';
import { extractFieldUniforms, packUniforms } from '../gpu/field-uniforms.mjs';
import { SKY_STRUCTS } from '../gpu/pbr-include.mjs';

export const NO_STATS = {
  visibleClusters: 0, visibleTriangles: 0, cullPercent: 0, drawCalls: 0,
  culledFrustum: 0, culledCone: 0, culledLod: 0, culledOcclusion: 0,
  perLodVisible: [0, 0, 0, 0], overflow: 0, droppedTiles: 0, traversalOverflowCount: 0, statsScope: 'full',
};

export async function readMeshletStatsImpl(id, device, queue, g, batch, state, cullU32, computePipeline, useBvhTraversal, cullGrids, groups, onReplay) {
  const { readback, visible } = g;
  const enc = device.createCommandEncoder();
  let statsScope = 'full';
  if (!state.enableStats && batch.count > 0 && g.bvhMod && typeof enc.beginComputePass === 'function') {
    if (!g.pipes.statsPass1) {
      const onC = { G4_STATS: 1 };
      g.pipes.statsReset = computePipeline(g.bvhLayout, g.bvhMod, 'cs_reset_clod', onC);
      g.pipes.statsPass1 = computePipeline(g.bvhLayout, g.bvhMod, 'cs_bvh_traverse_pass1', onC);
      g.pipes.statsDirect = computePipeline(g.bvhLayout, g.bvhMod, 'cs_cull_direct', onC);
      g.pipes.statsPass2 = computePipeline(g.bvhLayout, g.bvhMod, 'cs_hiz_retest_pass2', onC);
    }
    const useBvh = useBvhTraversal(), [bvhGrid, dirGrid] = cullGrids();
    const p = enc.beginComputePass();
    const bg = groups().bvh;
    p.setPipeline(g.pipes.statsReset); p.setBindGroup(0, bg); p.dispatchWorkgroups(1, 1, 1);
    p.setPipeline(useBvh ? g.pipes.statsPass1 : g.pipes.statsDirect); p.setBindGroup(0, bg); p.dispatchWorkgroups(...(useBvh ? bvhGrid : dirGrid));
    p.setPipeline(g.pipes.bvhClamp); p.setBindGroup(0, bg); p.dispatchWorkgroups(1, 1, 1);
    p.end();
    const twoPass = (cullU32[35] & 2048) !== 0;
    if (twoPass && g.hiZ?.view && g.pass2Ind) {
      enc.copyBufferToBuffer(g.draw, 36, g.pass2Ind, 0, 12);
      const bg2 = groups().bvhPass2;
      const p2 = enc.beginComputePass();
      p2.setPipeline(g.pipes.statsPass2); p2.setBindGroup(0, bg2);
      if (typeof p2.dispatchWorkgroupsIndirect === 'function') p2.dispatchWorkgroupsIndirect(g.pass2Ind, 0);
      else p2.dispatchWorkgroups(Math.ceil(Math.min(batch.maxVisibleClusters, 65535) / 64), 1, 1);
      p2.setPipeline(g.pipes.bvhClamp); p2.setBindGroup(0, bg2); p2.dispatchWorkgroups(1, 1, 1);
      p2.end();
    } else if (twoPass) statsScope = 'pass1';
    onReplay();
  }
  enc.copyBufferToBuffer(g.draw, 0, readback, 0, 96);
  queue.submit([enc.finish()]);
  await readback.mapAsync(GPUMapMode.READ);
  const u = new Uint32Array(readback.getMappedRange(0, 96).slice(0));
  readback.unmap();
  const visibleClusters = u[1] + u[5];
  const visibleTriangles = u[12], culledFrustum = u[13], culledCone = u[14], culledLod = u[15];
  const l0 = u[16], l1 = u[17], l2 = u[18], l3 = u[19], culledOcclusion = u[20], droppedTiles = u[21], overflow = u[22], traversalOverflowCount = u[23];
  if (overflow) warnOnce(`Meshlet runtime "${id}" has room for ${visible.size >>> 3} visible clusters and dropped some. Raise errorThresholdPx or split it into several runtimes.`);
  if (droppedTiles) warnOnce(`Meshlet runtime "${id}" had more work than its queue holds and dropped some. Split it into several runtimes.`);
  if (traversalOverflowCount) warnOnce(`Meshlet runtime "${id}" triggered BVH traversal stack fallback ${traversalOverflowCount} times.`);
  return {
    visibleClusters, visibleTriangles,
    cullPercent: batch.totalWork > 0 ? Number((((batch.totalWork - visibleClusters) / batch.totalWork) * 100).toFixed(2)) : 0,
    drawCalls: u[5] > 0 ? 2 : 1,
    culledFrustum, culledCone, culledLod, culledOcclusion,
    perLodVisible: [l0, l1, l2, l3], overflow, droppedTiles, traversalOverflowCount, statsScope,
  };
}

const F32_MAX = 3.4028234663852886e38;

/**
 * Gives a function from uniform values to the statements that set those which are not the declared ones: a meshlet
 * shader has no buffer for them. Values that draw the same give the same text.
 */
export function uniformAssigner(wgsl, graph) {
  const fields = extractFieldUniforms({ uniforms: graph?.uniforms, wgsl }), declared = packUniforms(fields, null);
  return (values) => {
    if (!values || Array.isArray(values)) return ''; // a graph lists its uniforms here, a material holds their values
    const now = packUniforms(fields, values);
    return fields.map(({ wgslField, wgslType, defaultValue }, k) => {
      const width = Number(/^vec(\d)/.exec(wgslType)?.[1] ?? 1), v = Array.from(now.subarray(k * 4, k * 4 + width));
      if (defaultValue != null && v.every((x, i) => x === declared[k * 4 + i])) return '';
      // A number too large for 32 bits is infinity by now, which WGSL cannot write down
      return `g4u.${wgslField}=${wgslType}(${v.map((x) => `${Math.max(-F32_MAX, Math.min(F32_MAX, x))}f`).join(',')});`;
    }).join('');
  };
}

/**
 * Shared WGSL field-material codegen for forward 1x & VisBuffer meshlets (`0 KB` in eager `@gelatin/engine/meshlet`).
 * Matches regular mesh `buildCustomFieldPbrWgsl` across `normal` (`normalSpace: 'tangent' | 'world'`),
 * `height` (analytic AD or `dpdx`/`dpdy`), `normalOffset`, `clearcoat`, `clearcoatRoughness` (`0.02` floor + gAa),
 * `clearcoatIor`, `clearcoatNormal`, `thickness`, `sss`, `specular`, `sheenColor`/`sheenRoughness`, `ao`, and `emissive`.
 * Uniforms are written into the shader with the values the material has now; a value set later needs a new shader.
 */
export function compileMeshletFieldEval(fieldOrGraph, opts = {}, vars = {}) {
  const isObj = fieldOrGraph && typeof fieldOrGraph === 'object';
  const graph = isObj ? (fieldOrGraph.fieldGraph ?? fieldOrGraph.graph ?? fieldOrGraph) : (opts?.fieldGraph ?? opts?.graph ?? opts ?? {});
  const s = String(isObj ? (fieldOrGraph.wgsl ?? graph.wgsl ?? '') : (fieldOrGraph || ''));
  const hIn = /\bstruct\s+G4FieldInput\b/.test(s), hOut = /\bstruct\s+G4MaterialOut\b/.test(s);
  const inBody = /\bstruct\s+G4FieldInput\s*\{([^}]*)\}/.exec(s)?.[1] ?? '';
  const outBody = /\bstruct\s+G4MaterialOut\s*\{([^}]*)\}/.exec(s)?.[1] ?? '';
  const hasOut = (name) => (hOut ? new RegExp(`\\b${name}\\s*:`).test(outBody) : false);
  const pre = (!hIn ? 'struct G4FieldInput{pos:vec3f,normal:vec3f,uv:vec2f,time:f32,curvature:f32,cavity:f32,thickness:f32,viewDir:vec3f,cameraPos:vec3f};\n' : '')
    + (!hOut ? 'struct G4MaterialOut{color:vec3f,roughness:f32,metallic:f32,height:f32,emissive:vec3f,clearcoat:f32};\n' : '');
  const hU = /\bstruct\s+G4FieldUniforms\b/.test(s);
  const hAo = hasOut('ao'), hNo = hasOut('normalOffset'), hNrm = hasOut('normal'), hOp = hasOut('opacity');
  const hH = !hOut || hasOut('height'), hEm = !hOut || hasOut('emissive'), hCo = !hOut || hasOut('clearcoat');
  const hCcr = hasOut('clearcoatRoughness'), hSpec = hasOut('specular'), hShC = hasOut('sheenColor'), hShR = hasOut('sheenRoughness'), hSss = hasOut('sss');
  const hTh = Boolean(graph?.hasThickness || opts?.hasThickness || hasOut('thickness'));
  const hCcIor = Boolean(graph?.hasClearcoatIor || opts?.hasClearcoatIor || hasOut('clearcoatIor'));
  const hCcNrm = Boolean(graph?.hasClearcoatNormal || opts?.hasClearcoatNormal || hasOut('clearcoatNormal'));
  const worldNrm = (opts?.normalSpace ?? graph?.normalSpace) === 'world';
  const usePom = Boolean(/\bfn\s+g4_eval_material_height\b/.test(s) && /\bG4_POM_MIN\b/.test(s));
  const hScale = (opts?.heightUnits ?? graph?.heightUnits) === 'metres' ? '1.0' : '0.35';
  const gradFn = opts?.heightGradFn || graph?.heightGradFn || (s.match(/\bfn\s+([A-Za-z0-9_]+_height_grad)\s*\(/)?.[1] ?? null);
  const hasAnalyticGrad = Boolean(gradFn && new RegExp(`\\bfn\\s+${gradFn}\\b`).test(s));

  const { pos = 'i.worldPos', ng = 'Ng', uv = 'i.uv', attr = 'i.attr', mat = 'm', materialId = 'i.mdata.x' } = vars;
  const wPos = `${pos}+u_frame.rteOrigin.xyz`, wCam = 'u_frame.camPosTime.xyz+u_frame.rteOrigin.xyz';
  const buildFiExpr = (posExpr, uvExpr) => {
    const fiMap = {
      pos: posExpr, normal: ng, uv: uvExpr, time: 'u_frame.camPosTime.w',
      materialId,
      curvature: `${attr}.x`, cavity: `${attr}.y`, thickness: `${attr}.w`,
      viewDir: 'Vf', cameraPos: wCam,
      tangent: 'vec4f(0.0)', worldTan: 'vec4f(0.0)', uv1: uvExpr, localPos: posExpr, vertexScalar: '0.0',
      sceneAO: '1.0', contactProximity: '1.0', rainShelter: '0.0',
      dpPos: 'sqrt(dx*dx+dy*dy)', dpUv: 'sqrt(ux*ux+uy*uy)', dpLocalPos: 'sqrt(dx*dx+dy*dy)',
      duvDx: 'ux', duvDy: 'uy', dposDx: 'dx', dposDy: 'dy', dlocalDx: 'dx', dlocalDy: 'dy',
    };
    let args;
    if (!hIn) {
      args = [posExpr, ng, uvExpr, 'u_frame.camPosTime.w', `${attr}.x`, `${attr}.y`, `${attr}.w`, 'Vf', wCam];
    } else {
      args = [];
      for (const fm of inBody.matchAll(/([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([^,;]+)/g)) {
        const fnm = fm[1], ftp = fm[2].trim();
        if (fnm === 'vCol' || fnm === 'vertexColor') args.push(ftp.startsWith('vec3') ? 'vec3f(1.0)' : 'vec4f(1.0)');
        else if (fnm in fiMap) args.push(fiMap[fnm]);
        else args.push(ftp.startsWith('vec4') ? 'vec4f(0.0)' : ftp.startsWith('vec3') ? 'vec3f(0.0)' : ftp.startsWith('vec2') ? 'vec2f(0.0)' : ftp === 'u32' ? '0u' : ftp === 'i32' ? '0' : ftp === 'bool' ? 'false' : '0.0');
      }
    }
    return `G4FieldInput(${args.join(',')})`;
  };
  const assigned = hU ? uniformAssigner(s, graph)(opts?.uniforms ?? fieldOrGraph?.uniforms) : '';
  // G4_POM_MIN and G4_POM_MAX are the relief range of the declared values.
  const pomRange = assigned && usePom && /\bfn\s+g4_pom_range\b/.test(s) ? 'let pRg=g4_pom_range(g4u);let G4_POM_MIN=pRg.x;let G4_POM_MAX=pRg.y;' : '';
  const uniDecl = hU
    ? `${/\bfn\s+g4_default_uniforms\b/.test(s) ? 'var g4u:G4FieldUniforms=g4_default_uniforms();' : 'var g4u:G4FieldUniforms;'}${assigned}${pomRange}`
    : '';
  const hCall = (fiExpr) => (hU ? `g4_eval_material_height(${fiExpr},g4u)` : `g4_eval_material_height(${fiExpr})`);
  let gradCall = hasAnalyticGrad ? `${gradFn}(fi)` : '';
  if (hasAnalyticGrad && hU && new RegExp(`\\bfn\\s+${gradFn}\\s*\\([^)]*,`).test(s)) gradCall = `${gradFn}(fi,g4u)`;

  const tbnDecl = !worldNrm && (hNrm || hCcNrm) ? `let fTbn=cotF(${ng},dx,dy,ux,uy);` : '';
  const nrmCode = hNrm
    ? (worldNrm ? `N=safeNormalize(fo.normal,${ng});` : `let fN0=safeNormalize(fo.normal,vec3f(0.0,0.0,1.0));N=safeNormalize(fTbn*vec3f(fN0.xy*${mat}.texMapping.w,max(fN0.z,0.05)),${ng});`)
    : '';
  const bumpCode = hasAnalyticGrad
    ? `let hg=${gradCall};let sg=hg-${ng}*dot(hg,${ng});N=safeNormalize(N-sg*(${mat}.texMapping.w*${hScale}),${ng});`
    : (usePom
      ? `let pT0=safeNormalize(cross(select(vec3f(0.0,1.0,0.0),vec3f(1.0,0.0,0.0),abs(${ng}.y)>0.95),${ng}),vec3f(1.0,0.0,0.0));let pB0=cross(${ng},pT0);let pEps=clamp(max(length(dx),length(dy))*0.5,1e-4,0.05);let pETx=dot(pT0*pEps,pR1)*pInv;let pETy=dot(pT0*pEps,pR2)*pInv;let pEBx=dot(pB0*pEps,pR1)*pInv;let pEBy=dot(pB0*pEps,pR2)*pInv;let pHT=${hCall(buildFiExpr('pHitP+pT0*pEps', 'pHitU+ux*pETx+uy*pETy'))};let pHB=${hCall(buildFiExpr('pHitP+pB0*pEps', 'pHitU+ux*pEBx+uy*pEBy'))};let pSg=pT0*((pHT-fo.height)/pEps)+pB0*((pHB-fo.height)/pEps);N=safeNormalize(N-pSg*(${mat}.texMapping.w*${hScale}),${ng});`
      : (hH ? `let dhx=dpdx(fo.height);let dhy=dpdy(fo.height);let r1=cross(dy,${ng});let r2=cross(${ng},dx);let dt=dot(dx,r1);N=safeNormalize(N-select(vec3f(0.0),(dhx*r1+dhy*r2)/dt,abs(dt)>1e-30)*(${mat}.texMapping.w*${hScale}),${ng});` : ''));
  const noCode = hNo ? `N=safeNormalize(N+fo.normalOffset,${ng});` : '';

  const matMods = [];
  if (hSss) matMods.push(`${mat}.absorptionSss.w=clamp(fo.sss,0.0,1.0);`);
  if (hSpec) matMods.push(`let spF0=clamp(0.04*max(fo.specular,0.0),0.0,0.99);let spS=sqrt(spF0);${mat}.metalClearcoat.w=(1.0+spS)/max(1.0-spS,1e-4);`);
  if (hShC || hShR) matMods.push(`g4_fShOn=true;g4_fShC=${hShC ? 'max(fo.sheenColor,vec3f(0.0))' : 'vec3f(0.0)'};g4_fShR=${hShR ? 'clamp(fo.sheenRoughness,0.07,1.0)' : '0.5'};`);
  if (hCcIor) {
    matMods.push('g4_cc.w=clamp(fo.clearcoatIor,1.0,3.0);');
  } else {
    const staticCcIor = Number(opts?.clearcoatIor);
    if (Number.isFinite(staticCcIor) && Math.abs(staticCcIor - 1.5) > 1e-6) {
      const clamped = Math.max(1, Math.min(3, staticCcIor));
      const lit = Number.isInteger(clamped) ? `${clamped}.0` : String(clamped);
      matMods.push(`g4_cc.w=${lit};`);
    }
  }
  const ccNrmCode = hCcNrm
    ? (worldNrm
      ? `g4_cc=vec4f(safeNormalize(fo.clearcoatNormal,${ng}),g4_cc.w);`
      : `let fCN0=safeNormalize(fo.clearcoatNormal,vec3f(0.0,0.0,1.0));g4_cc=vec4f(safeNormalize(fTbn*vec3f(fCN0.xy*${mat}.texMapping.w,max(fCN0.z,0.05)),${ng}),g4_cc.w);`)
    : '';

  const evalBlock = usePom
    ? `${uniDecl}let p0W=${wPos};var pHitP=p0W;var pHitU=${uv};g4_pomSh=1.0;let pR1=cross(dy,${ng});let pR2=cross(${ng},dx);let pDt=dot(dx,pR1);let pInv=select(0.0,1.0/pDt,abs(pDt)>1e-24);let pNoV=dot(${ng},Vf);let pSpan=max(G4_POM_MAX-G4_POM_MIN,0.0);let pDepth=pSpan*max(${mat}.texMapping.w*${hScale},0.0)*smoothstep(0.05,0.25,pNoV);if(pDepth>1e-5&&pSpan>1e-6){let pVTan=Vf-${ng}*pNoV;let pFullP=(-pVTan/max(pNoV,0.25))*pDepth;let pFSx=dot(pFullP,pR1)*pInv;let pFSy=dot(pFullP,pR2)*pInv;let pFullU=ux*pFSx+uy*pFSy;let pInvS=1.0/pSpan;let pH0=clamp((${hCall(buildFiExpr('p0W', uv))}-G4_POM_MIN)*pInvS,0.0,1.0);var pT=0.0;if(pH0<1.0){let pN=u32(round(mix(24.0,8.0,clamp(pNoV,0.0,1.0))));let pDtS=1.0/f32(pN);var pLo=0.0;var pHi=1.0;var pHLo=pH0;var pHHi=pH0;var pFound=false;for(var ps=1u;ps<=pN;ps+=1u){let pt=f32(ps)*pDtS;let ph=clamp((${hCall(buildFiExpr('p0W+pFullP*pt', `${uv}+pFullU*pt`))}-G4_POM_MIN)*pInvS,0.0,1.0);if(ph>=1.0-pt){pHi=pt;pHHi=ph;pFound=true;break;}pLo=pt;pHLo=ph;}if(pFound){for(var pr=0u;pr<4u;pr+=1u){let pm=0.5*(pLo+pHi);let phm=clamp((${hCall(buildFiExpr('p0W+pFullP*pm', `${uv}+pFullU*pm`))}-G4_POM_MIN)*pInvS,0.0,1.0);if(phm>=1.0-pm){pHi=pm;pHHi=phm;}else{pLo=pm;pHLo=phm;}}let dLo=(1.0-pLo)-pHLo;let dHi=pHHi-(1.0-pHi);pT=mix(pLo,pHi,clamp(dLo/max(dLo+dHi,1e-6),0.0,1.0));}else{pT=1.0;}}pHitP=p0W+pFullP*pT;pHitU=${uv}+pFullU*pT;let pHitH=1.0-pT;let pSun=safeNormalize(u_frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));let pNoL=dot(${ng},pSun);if(u_frame.sunDirPower.w>1e-4&&pNoL>0.01&&pHitH<0.999){let pLTan=pSun-${ng}*pNoL;let pShP=(pLTan/max(pNoL,0.15))*((1.0-pHitH)*pDepth);let pSSx=dot(pShP,pR1)*pInv;let pSSy=dot(pShP,pR2)*pInv;let pShU=ux*pSSx+uy*pSSy;var pOcc=0.0;for(var pk=1u;pk<=8u;pk+=1u){let pu=(f32(pk)-0.5)*0.125;let pRayH=pHitH+pu*(1.0-pHitH);let pShH=clamp((${hCall(buildFiExpr('pHitP+pShP*pu', 'pHitU+pShU*pu'))}-G4_POM_MIN)*pInvS,0.0,1.0);pOcc=max(pOcc,(pShH-pRayH-0.015)*(1.0-pu*0.5)*4.5);}g4_pomSh=clamp(1.0-pOcc,0.0,1.0);}}let fi=${buildFiExpr('pHitP', 'pHitU')};let fo=${hU ? 'g4_eval_material(fi,g4u)' : 'g4_eval_material(fi)'};`
    : `let fi=${buildFiExpr(wPos, uv)};${uniDecl}let fo=${hU ? 'g4_eval_material(fi,g4u)' : 'g4_eval_material(fi)'};`;

  const body = `let xF=u32(round(max(${mat}.windFlags.z,0.0)));${usePom ? `let dnx=dpdx(${ng});let dny=dpdy(${ng});let gAa=select(clamp(0.25*max(dot(dnx,dnx),dot(dny,dny)),0.0,0.18),0.0,(xF&16u)!=0u);` : ''}`
    + `let Vf=safeNormalize(u_frame.camPosTime.xyz-${pos},vec3f(0.0,0.0,1.0));`
    + evalBlock
    + (hOp ? `if(${mat}.optics.w>0.001&&clamp(fo.opacity,0.0,1.0)<${mat}.optics.w){discard;}` : '')
    + `var N=${ng};${tbnDecl}${nrmCode}${bumpCode}${noCode}`
    + (usePom ? '' : `let dnx=dpdx(N);let dny=dpdy(N);let gAa=select(clamp(0.25*max(dot(dnx,dnx),dot(dny,dny)),0.0,0.18),0.0,(xF&16u)!=0u);`)
    + `let ao=clamp(mix(1.0,clamp(${attr}.y,0.05,1.0),clamp(${mat}.wearCavity.y*0.45,0.0,1.0))${hAo ? '*clamp(fo.ao,0.05,1.0)' : ''},0.08,1.0);`
    + `${matMods.join('')}${ccNrmCode}`
    + `let rg0=clamp(fo.roughness,0.03,0.98);let rgOut=sqrt(clamp(rg0*rg0+gAa,0.0009,0.9604));`
    + `let cr0=${hCcr ? 'clamp(fo.clearcoatRoughness,0.02,0.95)' : `clamp(${mat}.metalClearcoat.z,0.02,0.95)`};let crOut=sqrt(clamp(cr0*cr0+gAa,0.0004,0.9025));`;

  const patchPre = (basePre) => {
    let out = basePre;
    if (hSss) out = out.replace(/G4_SSS&&/g, 'true&&');
    if (usePom) {
      out = `${out}\nvar<private> g4_pomSh:f32=1.0;`
        .replace('sh*=mix(1.0,smoothstep(0.12,0.68,ao),0.35*(1.0-max(dot(N,sd),0.0)));',
          'sh*=g4_pomSh*mix(1.0,smoothstep(0.12,0.68,ao),0.35*(1.0-max(dot(N,sd),0.0)));');
    }
    if (hShC || hShR) {
      out = `${out}\nvar<private> g4_fShC:vec3f;var<private> g4_fShR:f32;var<private> g4_fShOn:bool;`
        .replace('/*G4_FSH*/', 'if(g4_fShOn){shC=g4_fShC;shR=clamp(g4_fShR,0.07,1.0);shM=max(shC.r,max(shC.g,shC.b));}')
        .replaceAll('G4_KHR_EXT&&bp.shM>0.001', '(G4_KHR_EXT||g4_fShOn)&&bp.shM>0.001')
        .replaceAll('G4_KHR_EXT&&q.shM>0.001', '(G4_KHR_EXT||g4_fShOn)&&q.shM>0.001')
        .replaceAll('G4_KHR_EXT&&shM>0.001', '(G4_KHR_EXT||g4_fShOn)&&shM>0.001');
    }
    return out;
  };

  return {
    src: `${pre}${s}`,
    body,
    patchPre,
    attrExpr: hTh ? `vec4f(${attr}.xyz,clamp(fo.thickness,0.0,1.0))` : attr,
    ccExpr: hCo ? 'clamp(fo.clearcoat,0.0,1.0)' : `${mat}.metalClearcoat.y`,
    emExpr: hEm ? `max(fo.emissive,vec3f(0.0))*${mat}.emissiveStrength.w` : `(${mat}.emissiveStrength.rgb*${mat}.emissiveStrength.w)`,
  };
}

/** Lazy custom `defineMaterial()` WGSL wrapper for forward meshlet rendering (`0 KB` in base `@gelatin/engine/meshlet`). */
export function buildMeshletFieldRenderWgsl(fieldWgsl, renderPre, viz, fsEntries, opts = {}) {
  const ev = compileMeshletFieldEval(fieldWgsl, opts, { pos: 'i.worldPos', ng: 'Ng', uv: 'i.uv', attr: 'i.attr', mat: 'm' });
  return `${ev.patchPre(renderPre)}\n${ev.src}\nfn evalMeshletShade(i:MO,ff:bool)->vec4f{${viz}${ev.body}return shadePbrSurface(PbrVsOut(i.clip,i.worldPos,i.worldNorm,i.uv,${ev.attrExpr},i.worldRad,i.mdata.x,i.mdata.y,0.0),m,Ng,N,dx,dy,ux,uy,max(fo.color,vec3f(0.0)),rgOut,clamp(fo.metallic,0.0,1.0),${ev.ccExpr},crOut,ao,${ev.emExpr});}\n${fsEntries}`;
}

/** Lazy alpha-tested cutout meshlet shadow & pick shaders (`C1.6`, `0 KB` in eager `@gelatin/engine/meshlet`). */
const CUT_HDR = `${SKY_STRUCTS}struct MaterialGpu{baseColorRough:vec4f,metalClearcoat:vec4f,emissiveStrength:vec4f,texMapping:vec4f,wearCavity:vec4f,wearColorAniso:vec4f,anisoParams:vec4f,optics:vec4f,absorptionSss:vec4f,windFlags:vec4f};struct MD{b:vec4f,pb:vec4f,cn:vec4f,er:vec2f,vo:u32,to:u32,packed:u32,gi:u32,pi:u32,ci:u32};struct MI{m0:vec4f,m1:vec4f,m2:vec4f,p:vec4f,d:vec4u,w:vec4u};struct AI{b:vec4f,i:vec4u,qb:vec4f,bvhInfo:vec4u,l:array<vec4f,8>};struct QP{g:vec4u,r:vec4f};struct QPV{p:vec3f,u:vec2f};fn xP(i:MI,p:vec3f)->vec3f{let q=vec4f(p,1.0);return vec3f(dot(i.m0,q),dot(i.m1,q),dot(i.m2,q));}@group(0)@binding(0)var<uniform>u_frame:FrameUniforms;@group(0)@binding(1)var<storage,read>materials:array<MaterialGpu>;@group(0)@binding(2)var albedoTex:texture_2d_array<f32>;@group(1)@binding(0)var<uniform>up:QP;@group(1)@binding(1)var<storage,read>vc:array<vec2u>;@group(1)@binding(2)var<storage,read>md:array<MD>;@group(1)@binding(3)var<storage,read>gs:array<u32>;@group(1)@binding(4)var<storage,read>mi:array<MI>;@group(1)@binding(5)var<storage,read>ais:array<AI>;@group(1)@binding(6)var<storage,read>meshletMaterials:array<MaterialGpu>;@group(1)@binding(7)var oA:texture_2d_array<f32>;fn qPU(qOff:u32,gv:u32,qb:vec4f)->QPV{let o=qOff+gv*4u;let w0=gs[o];let w1=gs[o+1u];let w3=gs[o+3u];return QPV(qb.xyz+vec3f(f32(w0&0xffffu),f32(w0>>16u),f32(w1&0xffffu))*(qb.w*(1.0/65535.0)),unpack2x16float(w3));}`;
const CUT_STEP = `let v=vc[up.g.w+ii];let n=mi[v.x];let m=md[v.y];let tc=(m.packed>>8u)&0xffu;let tri=vi/3u;if(tri>=tc){return`;
const CUT_PULL = `let lane=vi-tri*3u;let wL=select(lane,select(lane,3u-lane,lane!=0u),(n.w.z&32u)!=0u);let gv=gs[up.g.y+m.vo+extractBits(gs[up.g.z+m.to+tri],wL*8u,8u)];let qv=qPU(up.g.x,gv,ais[n.w.w].qb);`;
const CUTOUT_TEST_BODY = `var m:MaterialGpu;if(up.r.y>0.5){m=meshletMaterials[min(i.mid,max(arrayLength(&meshletMaterials),1u)-1u)];}else{m=materials[min(i.mid,max(arrayLength(&materials),1u)-1u)];}let cut=m.optics.w;if(cut>0.001){let mf=u32(round(max(m.windFlags.w,0.0)));let op=select(1.0,f32((mf>>8u)&4095u)/4095.0,(mf&8u)!=0u);let li=i32(round(m.texMapping.x));var ta=1.0;if(li>=0){let uv=i.uv*max(m.texMapping.y,0.001);let lu=u32(li);if(up.r.z>0.5){ta=textureSampleLevel(oA,texSampler,uv,lu,0.0).a;}else if((mf&16u)!=0u){ta=textureSampleLevel(extAlbedoTex,texSampler,uv,lu,0.0).a;}else{ta=textureSampleLevel(albedoTex,texSampler,uv,lu,0.0).a;}}if(ta*op<cut){discard;}}`;

export function buildMeshletCutoutShadowWgsl() {
  return `${CUT_HDR}@group(0)@binding(3)var texSampler:sampler;@group(0)@binding(4)var<uniform>u_cascade:vec4u;@group(0)@binding(6)var extAlbedoTex:texture_2d_array<f32>;struct MSO{@builtin(position)clip:vec4f,@location(0)uv:vec2f,@location(1)@interpolate(flat)mid:u32};@vertex fn vs_meshlet_shadow(@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->MSO{var o:MSO;${CUT_STEP} MSO(vec4f(0.0,0.0,2.0,1.0),vec2f(),0u);}${CUT_PULL}let wp=xP(n,qv.p);var s=u_frame.shadowViewProj0;if(u_cascade.x==1u){s=u_frame.shadowViewProj1;}else if(u_cascade.x==2u){s=u_frame.shadowViewProj2;}else if(u_cascade.x>=3u){s=u_frame.shadowViewProj3;}o.clip=s*vec4f(wp,1.0);o.uv=qv.u;o.mid=n.d.z;return o;}@fragment fn fs_meshlet_shadow(i:MSO){${CUTOUT_TEST_BODY}}`;
}

export function buildMeshletCutoutPickWgsl() {
  return `${CUT_HDR}@group(0)@binding(5)var texSampler:sampler;@group(0)@binding(14)var extAlbedoTex:texture_2d_array<f32>;struct MPO{@builtin(position)clip:vec4f,@location(0)@interpolate(flat)pid:u32,@location(1)uv:vec2f,@location(2)@interpolate(flat)mid:u32};@vertex fn vs_meshlet_pick(@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->MPO{var o:MPO;${CUT_STEP} MPO(vec4f(0.0,0.0,2.0,1.0),0u,vec2f(),0u);}${CUT_PULL}o.clip=u_frame.viewProj*vec4f(xP(n,qv.p),1.0);o.pid=n.d.w;o.uv=qv.u;o.mid=n.d.z;return o;}@fragment fn fs_meshlet_pick(i:MPO)->@location(0)vec4u{${CUTOUT_TEST_BODY}return vec4u(i.pid,0u,0u,1u);}`;
}
export const cutoutWgsl = (pick) => (pick ? buildMeshletCutoutPickWgsl() : buildMeshletCutoutShadowWgsl());

/** Inject lightmap WGSL for forward meshlets (supports both scene `matExt` and own `meshletMaterials` + `oA`). */
export function injectMeshletLightmapWgsl(code) {
  if (!code || !code.includes('/*G4_LIGHTMAP*/')) return code;
  const body = `if(G4_LIGHTMAP){if(up.r.y>0.5){let oc=u32(round(up.r.w));if(oc>0u&&oc+i.materialId<arrayLength(&meshletMaterials)){let lp=meshletMaterials[oc+i.materialId];let lF=u32(round(max(lp.baseColorRough.z,0.0)));let lO=lF&3u;let lI=lp.baseColorRough.y;let lL=i32(round(m.texMapping.x));if(lO>0u&&lL>=0&&u32(lL)+lO<textureNumLayers(oA)){let lR=lp.baseColorRough.w;let lS0=lp.metalClearcoat.zw;let lS=select(lS0,vec2f(1.0),dot(lS0,lS0)<1e-8);let lP=i.uv*lS;var lU=lP+lp.metalClearcoat.xy;if(abs(lR)>1e-6){let lc=cos(lR);let ls=sin(lR);lU=vec2f(lP.x*lc+lP.y*ls,lP.y*lc-lP.x*ls)+lp.metalClearcoat.xy;}let lC=textureSampleLevel(oA,texSampler,lU,u32(lL)+lO,0.0).rgb;let lD=al*(1.0-mt)*lC*(lI*INV_PI);if((lF&8u)!=0u){indRd=lD;}else{indRd+=lD;}}}}else{let lb=i.materialId*16u;if(lb+15u<arrayLength(&matExt)){let lF=u32(round(max(matExt[lb+3u].w,0.0)));let lO=lF&3u;let lI=matExt[lb+3u].z;let lL=i32(round(m.texMapping.x));let lEx=(mf0&16u)!=0u;let lMx=select(textureNumLayers(albedoTex),textureNumLayers(extAlbedoTex),lEx);if(lO>0u&&lL>=0&&u32(lL)+lO<lMx){let lR=matExt[lb+7u].w;let lS0=matExt[lb+11u].zw;let lS=select(lS0,vec2f(1.0),dot(lS0,lS0)<1e-8);let lP=i.uv*lS;var lU=lP+matExt[lb+9u].zw;if(abs(lR)>1e-6){let lc=cos(lR);let ls=sin(lR);lU=vec2f(lP.x*lc+lP.y*ls,lP.y*lc-lP.x*ls)+matExt[lb+9u].zw;}var lC=vec3f(0.0);if(lEx){lC=textureSampleLevel(extAlbedoTex,texSampler,lU,u32(lL)+lO,0.0).rgb;}else{lC=textureSampleLevel(albedoTex,texSampler,lU,u32(lL)+lO,0.0).rgb;}let lD=al*(1.0-mt)*lC*(lI*INV_PI);if((lF&8u)!=0u){indRd=lD;}else{indRd+=lD;}}}}}`;
  return code.replace('/*G4_LIGHTMAP*/', body);
}

/** Lazy desktop VisBuffer mount helper (`0 KB` in base `@gelatin/engine/meshlet`). */
export function mountMeshletVisBufferImpl(visMod, id, device, queue, host, opts, snap, multiSlab, core, useSceneMaterials, state, textureSlots, encodePass2HiZ, dropFwd, changed) {
  const s0 = snap();
  if (s0.looks?.some((m) => !visMod.isVisBufferMaterialEligible(m))) return null;
  if (!visMod.shouldUseVisBuffer(host, opts, s0.batch.totalWork, device)) return null;
  const slab0 = multiSlab.slabs[0], field = s0.field;
  const computeTraits = () => {
    const now = snap().looks;
    if (!now.length) return { hasPictures: true, hasCoat: true, hasAniso: true, hasSss: true, hasTriplanar: false, hasLightmap: false, hasKhrExt: false };
    const any = (fn) => now.some(fn);
    return {
      hasPictures: any((m) => Boolean((m.texture && m.texture !== 'none') || textureSlots.some((k) => Boolean(m[k])))),
      hasCoat: any((m) => (m.clearcoat ?? 0) > 0.001 || Boolean(m.fieldGraph)),
      hasAniso: any((m) => Math.abs(m.anisotropy ?? 0) > 0.001),
      hasSss: any((m) => (m.sss ?? 0) > 0.001 || Boolean(m.fieldGraph?.wgsl?.includes('sss:'))),
      hasTriplanar: any((m) => (m.triplanar ?? 0) > 0.001),
      hasLightmap: any((m) => m.lightmapTexture != null),
      hasKhrExt: any((m) => (m.iridescence ?? 0) > 0.001 || (m.sheenColor && (m.sheenColor[0] > 0.001 || m.sheenColor[1] > 0.001 || m.sheenColor[2] > 0.001))
        || Math.abs((m.specularFactor ?? 1) - 1) > 1e-4
        || (m.specularColor && (Math.abs(m.specularColor[0] - 1) > 1e-4 || Math.abs(m.specularColor[1] - 1) > 1e-4 || Math.abs(m.specularColor[2] - 1) > 1e-4))
        || Boolean(m.sheenColorTexture || m.sheenRoughnessTexture || m.iridescenceTexture || m.iridescenceThicknessTexture || m.anisotropyTexture || m.thicknessTexture)),
    };
  };
  const vc = visMod.createVisBufferController({
    id, device, queue, renderer: host, fieldWgsl: field?.fieldGraph?.wgsl ?? null, fieldOpts: field, cullMode: s0.cullMode,
    swRaster: opts.swRaster ?? host?.opts?.swRaster ?? false,
    getResources: () => {
      const { g, textures } = snap(), b = g.dynB ?? [0, 0, 0], own3 = textures?.views().main ?? core.pbrBaker;
      return {
        ...slab0,
        instByteOff: 0, prevInstByteOff: b[0], infoByteOff: b[1], matByteOff: b[2],
        instWordOff: 0, prevInstWordOff: b[0] >>> 2, infoWordOff: b[1] >>> 2, matWordOff: b[2] >>> 2,
        geomSlab: g.geomSlabs?.[0], dynSlab: g.dynSlab, visList: g.visible, drawIndirect: g.draw,
        maxVisClusters: g.visible ? (g.visible.size >>> 3) : 65536,
        ownAlbedoView: own3.albedoView, ownNormalView: own3.normalView, ownOrmView: own3.ormView,
      };
    },
    getMaterialBins: () => { const b = snap().batch; return useSceneMaterials ? (b.places ?? b.usedMaterials) : b.usedMaterials; },
    getDrawParams: () => ({ vizMode: state.vizMode, useOwnMat: !useSceneMaterials, hasOwnTex: !useSceneMaterials, ownMatCount: snap().ownMatCount ?? 0, matTraits: computeTraits() }),
    onAfterPass1Depth: (enc, depthView, w, h) => encodePass2HiZ(enc, depthView, w, h),
  });
  host.registerVisBufferProvider?.(vc);
  state.visBufferActive = true;
  state.renderPath = vc.usePrimitiveIndex ? 'visbuffer-prim-index' : 'visbuffer-baseline';
  dropFwd();
  changed();
  return vc;
}

export async function loadOwnTexturesImpl(own, device, core, isValid, setTextures, placeMaterials, markDirty, changed) {
  try {
    const { MaterialTextures } = await import('../gpu/material-textures.mjs');
    if (!isValid()) return null;
    const t = new MaterialTextures(device, core.pbrBaker, { lazyBase: true, oneSet: true, onReady: () => { markDirty(); changed(); } });
    setTextures(t);
    for (const m of own) t.attach(m, null);
    placeMaterials();
    return t.ready;
  } catch {
    return null;
  }
}

export async function loadDagStreamerImpl(loadDagMod, dagOpt, device, caps, isValid, setDag, warnRt) {
  try {
    const { OutOfCoreDagStreamer } = await loadDagMod();
    if (!isValid()) return null;
    return setDag(new OutOfCoreDagStreamer(device, { isMobile: Boolean(caps.isMobileTbdr), lazySlabs: true, ...(typeof dagOpt === 'object' ? dagOpt : {}) }));
  } catch (e) {
    return warnRt('meshlet-dag-streamer-load-failed', e);
  }
}
