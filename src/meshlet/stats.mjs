// Lazy async on-demand GPU stats replay & readback (`0 KB` in eager `@gelatin/engine/meshlet`).
import { warnOnce } from '../core/index.mjs';

export async function readMeshletStatsImpl(ctx) {
  const { id, device, queue, g, batch, state, cullU32, computePipeline, useBvhTraversal, cullGrids, groups, onReplay } = ctx;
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

/** Lazy custom `defineMaterial()` WGSL wrapper for forward meshlet rendering (`0 KB` in base `@gelatin/engine/meshlet`). */
export function buildMeshletFieldRenderWgsl(fieldWgsl, renderPre, viz, fsEntries) {
  const s = String(fieldWgsl || ''), hIn = /\bstruct\s+G4FieldInput\b/.test(s), hOut = /\bstruct\s+G4MaterialOut\b/.test(s);
  const pre = (!hIn ? 'struct G4FieldInput{pos:vec3f,normal:vec3f,uv:vec2f,time:f32,curvature:f32,cavity:f32,thickness:f32,viewDir:vec3f,cameraPos:vec3f};\n' : '')
    + (!hOut ? 'struct G4MaterialOut{color:vec3f,roughness:f32,metallic:f32,height:f32,emissive:vec3f,clearcoat:f32};\n' : '');
  const hCam = !hIn || /\bcameraPos\s*:/.test(s), hU = /\bstruct\s+G4FieldUniforms\b/.test(s), hAo = /\bao\s*:/.test(s), hNo = /\bnormalOffset\s*:/.test(s);
  const hH = !hOut || /\bheight\s*:/.test(s), hEm = !hOut || /\bemissive\s*:/.test(s), hCo = !hOut || /\bclearcoat\s*:/.test(s);
  return `${renderPre}\n${pre}${s}\nfn evalMeshletShade(i:MO,ff:bool)->vec4f{${viz}let Vf=safeNormalize(u_frame.camPosTime.xyz-i.worldPos,vec3f(0.0,0.0,1.0));let fi=G4FieldInput(i.worldPos,Ng,i.uv,u_frame.camPosTime.w,i.attr.x,i.attr.y,i.attr.w${hCam ? ',Vf,u_frame.camPosTime.xyz' : ''});${hU ? (/\bfn\s+g4_default_uniforms\b/.test(s) ? 'var g4u=g4_default_uniforms();let fo=g4_eval_material(fi,g4u);' : 'var g4u:G4FieldUniforms;let fo=g4_eval_material(fi,g4u);') : 'let fo=g4_eval_material(fi);'}var N=Ng;${hH ? 'let dhx=dpdx(fo.height);let dhy=dpdy(fo.height);let r1=cross(dy,Ng);let r2=cross(Ng,dx);let dt=dot(dx,r1);N=safeNormalize(N-select(vec3f(0.0),(dhx*r1+dhy*r2)/dt,abs(dt)>1e-10)*(m.texMapping.w*0.35),Ng);' : ''}${hNo ? 'N=safeNormalize(N+fo.normalOffset,Ng);' : ''}let ao=clamp(mix(1.0,clamp(i.attr.y,0.05,1.0),clamp(m.wearCavity.y*0.45,0.0,1.0))${hAo ? '*clamp(fo.ao,0.05,1.0)' : ''},0.08,1.0);return shadePbrSurface(PbrVsOut(i.clip,i.worldPos,i.worldNorm,i.uv,i.attr,i.worldRad,i.mdata.x,i.mdata.y,0.0),m,Ng,N,dx,dy,ux,uy,max(fo.color,vec3f(0.0)),clamp(fo.roughness,0.03,0.98),clamp(fo.metallic,0.0,1.0),${hCo ? 'clamp(fo.clearcoat,0.0,1.0)' : 'm.metalClearcoat.y'},clamp(m.metalClearcoat.z,0.03,0.95),ao,${hEm ? 'max(fo.emissive,vec3f(0.0))*m.emissiveStrength.w' : '(m.emissiveStrength.rgb*m.emissiveStrength.w)'});}\n${fsEntries}`;
}
