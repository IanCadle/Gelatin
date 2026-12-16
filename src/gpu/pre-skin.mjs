// @gelatin/engine/gpu/pre-skin — Lazy Phase 1.5 Once-Per-Frame Compute Pre-Skinning + rg16float Raster Motion Vectors
// Eliminates 4x redundant vertex skinning across shadow cascades / main / pick / velocity passes, and writes exact
// unjittered per-object, pre-skinned, and wind-swayed rg16float raster motion vectors via fragment RENDER_ATTACHMENT.
import { COMMON_WGSL, G0_F, G0_FM, G1_I, V_COL } from './shaders-core.mjs';

export const PRE_SKIN_UNIFORM_BYTES = 96;

// Baseline WebGPU 1.0 compute pre-skinning (6 storage buffers <= 8, 0 illegal storage texture formats).
// Writes both current-frame and previous-frame skinned positions + current normal into dual output vertex buffers!
export const PRE_SKIN_WGSL = `struct PreSkinParams{
  morphWeights0:vec4f, morphWeights1:vec4f,
  morphIndices0:vec4u, morphIndices1:vec4u,
  counts:vec4u, // x=vertexCount, y=baseVertex, z=morphCount, w=morphBase
  offsets:vec4u, // x=outBaseVertex, y=jointCount, z=hasPrevJoints, w=0
};
struct BaseVert{px:f32,py:f32,pz:f32,nx:f32,ny:f32,nz:f32,u:f32,v:f32,a0:f32,a1:f32,a2:f32,a3:f32};
struct SkinWeight{j01:u32,j23:u32,w0:f32,w1:f32,w2:f32,w3:f32};
struct SkinnedOut{curPos:vec4f,curNorm:vec4f,prevPos:vec4f};
@group(0)@binding(0)var<uniform>u_ps:PreSkinParams;
@group(0)@binding(1)var<storage,read>srcVerts:array<BaseVert>;
@group(0)@binding(2)var<storage,read>skinWeights:array<SkinWeight>;
@group(0)@binding(3)var<storage,read>curJoints:array<mat4x4f>;
@group(0)@binding(4)var<storage,read>prevJoints:array<mat4x4f>;
@group(0)@binding(5)var<storage,read>morphDeltas:array<vec4f>;
@group(0)@binding(6)var<storage,read_write>outVerts:array<SkinnedOut>;
fn safeNorm(v:vec3f,fb:vec3f)->vec3f{let d=dot(v,v);return select(fb,v*inverseSqrt(d),d>1e-30);}
fn evalSkinMat(sw:SkinWeight,usePrev:bool)->mat4x4f{
  let j0=sw.j01&65535u;let j1=sw.j01>>16u;let j2=sw.j23&65535u;let j3=sw.j23>>16u;
  let ws=sw.w0+sw.w1+sw.w2+sw.w3;
  if(ws<=1e-5){return mat4x4f(vec4f(1.0,0.0,0.0,0.0),vec4f(0.0,1.0,0.0,0.0),vec4f(0.0,0.0,1.0,0.0),vec4f(0.0,0.0,0.0,1.0));}
  let iw=1.0/ws;let mj=max(u_ps.offsets.y,1u)-1u;
  if(usePrev&&u_ps.offsets.z!=0u){
    return prevJoints[min(j0,mj)]*(sw.w0*iw)+prevJoints[min(j1,mj)]*(sw.w1*iw)+prevJoints[min(j2,mj)]*(sw.w2*iw)+prevJoints[min(j3,mj)]*(sw.w3*iw);
  }
  return curJoints[min(j0,mj)]*(sw.w0*iw)+curJoints[min(j1,mj)]*(sw.w1*iw)+curJoints[min(j2,mj)]*(sw.w2*iw)+curJoints[min(j3,mj)]*(sw.w3*iw);
}
@compute @workgroup_size(64,1,1)
fn cs_pre_skin(@builtin(global_invocation_id)gid:vec3u){
  let lv=gid.x;if(lv>=u_ps.counts.x){return;}
  let sv=u_ps.counts.y+lv;let bv=srcVerts[sv];
  var lp=vec3f(bv.px,bv.py,bv.pz);var ln=vec3f(bv.nx,bv.ny,bv.nz);
  let mc=min(u_ps.counts.z,8u);
  if(mc>0u){
    let vs=u_ps.counts.x;let mb=u_ps.counts.w;
    for(var k=0u;k<8u;k++){
      if(k>=mc){break;}
      let w=select(u_ps.morphWeights1[k-4u],u_ps.morphWeights0[k],k<4u);
      let t=select(u_ps.morphIndices1[k-4u],u_ps.morphIndices0[k],k<4u);
      if(abs(w)>1e-5){let ix=mb+(t*vs+lv)*2u;lp+=morphDeltas[ix].xyz*w;ln+=morphDeltas[ix+1u].xyz*w;}
    }
  }
  let sw=skinWeights[sv];
  let sm=evalSkinMat(sw,false);let smP=evalSkinMat(sw,true);
  let cp=(sm*vec4f(lp,1.0)).xyz;let pp=(smP*vec4f(lp,1.0)).xyz;
  let c0=cross(sm[1].xyz,sm[2].xyz);let c1=cross(sm[2].xyz,sm[0].xyz);let c2=cross(sm[0].xyz,sm[1].xyz);
  let cn=safeNorm((c0*ln.x+c1*ln.y+c2*ln.z)*select(1.0,-1.0,dot(sm[0].xyz,c0)<0.0),ln);
  outVerts[u_ps.offsets.x+lv]=SkinnedOut(vec4f(cp,1.0),vec4f(cn,0.0),vec4f(pp,1.0));
}`;

// Raster motion vector pass writing unjittered screen-space UV velocity into rg16float via fragment RENDER_ATTACHMENT.
// Handles rigid object motion (prevInstances), wind-swayed foliage (prevTime), AND pre-skinned characters!
export const MOTION_VECTORS_WGSL = `${COMMON_WGSL}${G0_FM}
@group(1)@binding(0)var<storage,read>instances:array<RenderInstanceGpu>;
@group(1)@binding(1)var<storage,read>prevInstances:array<RenderInstanceGpu>;
@group(1)@binding(2)var<uniform>u_mv:vec4f; // x=prevTime, y=jitterX, z=jitterY, w=0
${V_COL}
struct VertexInDyn{@location(0)position:vec3f,@location(1)normal:vec3f,@location(2)uv:vec2f,@location(3)attr:vec4f,@location(4)vCol:vec4f,@location(5)uv1:vec2f,@location(6)tangent:vec4f,@location(7)prevPos:vec3f};
struct MvOut{@builtin(position)clip:vec4f,@location(0)curClip:vec4f,@location(1)prevClip:vec4f};
fn wSwayAt(p:vec3f,wf:f32,am:f32,fq:f32,sd:f32,tm:f32)->vec3f{
  let w=wf*am;if(w<=1e-5){return p;}
  let t=tm*max(fq,0.4)*(0.65+0.055*u_frame.waterWind.y);
  let d=safeNormalize(vec3f(u_frame.waterWind.z,0.0,u_frame.waterWind.w),vec3f(0.85,0.0,0.52));
  let pr=vec3f(-d.z,0.0,d.x);let sp=dot(p.xz,d.xz)*0.22+sd*TWO_PI;
  let g=sin(t*1.15+sp)*0.65+sin(t*2.45+sp*1.9+p.y*0.5)*0.35;
  let fl=sin(t*5.7+p.x*2.3+p.z*1.7+sd*13.0)*0.18;
  let m=clamp(u_frame.waterWind.y*0.11,0.15,2.5);
  let dp=(d*(g+0.22)+pr*fl)*(w*m);return p+vec3f(dp.x,-abs(g)*w*0.12*m,dp.z);
}
@vertex fn vs_motion_rigid(v:VertexInCol,@builtin(instance_index)ii:u32)->MvOut{
  let n=instances[ii];
  if((n.ids.z&1u)==0u){return MvOut(vec4f(2.0,2.0,2.0,1.0),vec4f(0.0),vec4f(0.0));}
  let np=prevInstances[min(ii,max(arrayLength(&prevInstances),1u)-1u)];
  let m=materials[n.ids.y];let sd=f32(n.ids.w&1023u)*0.0009765625;
  let wp=wSwayAt(xPos(n,v.position),v.attr.z,m.windFlags.x,m.windFlags.y,sd,u_frame.camPosTime.w);
  let pwp=wSwayAt(xPos(np,v.position),v.attr.z,m.windFlags.x,m.windFlags.y,sd,u_mv.x);
  let cc=u_frame.viewProj*vec4f(wp,1.0);
  let pc=u_frame.prevViewProj*vec4f(pwp,1.0);
  return MvOut(cc,cc,pc);
}
@vertex fn vs_motion_dynamic(v:VertexInDyn,@builtin(instance_index)ii:u32)->MvOut{
  let n=instances[ii];
  if((n.ids.z&1u)==0u){return MvOut(vec4f(2.0,2.0,2.0,1.0),vec4f(0.0),vec4f(0.0));}
  let np=prevInstances[min(ii,max(arrayLength(&prevInstances),1u)-1u)];
  let m=materials[n.ids.y];let sd=f32(n.ids.w&1023u)*0.0009765625;
  let wp=wSwayAt(xPos(n,v.position),v.attr.z,m.windFlags.x,m.windFlags.y,sd,u_frame.camPosTime.w);
  let pwp=wSwayAt(xPos(np,v.prevPos),v.attr.z,m.windFlags.x,m.windFlags.y,sd,u_mv.x);
  let cc=u_frame.viewProj*vec4f(wp,1.0);
  let pc=u_frame.prevViewProj*vec4f(pwp,1.0);
  return MvOut(cc,cc,pc);
}
@fragment fn fs_motion_vec(i:MvOut)->@location(0)vec2f{
  let cNdc=i.curClip.xy/max(abs(i.curClip.w),1e-6)*sign(i.curClip.w)-u_mv.yz;
  let pNdc=i.prevClip.xy/max(abs(i.prevClip.w),1e-6)*sign(i.prevClip.w);
  let cUv=vec2f(cNdc.x*0.5+0.5,0.5-cNdc.y*0.5);
  let pUv=vec2f(pNdc.x*0.5+0.5,0.5-pNdc.y*0.5);
  return pUv-cUv;
}`;

const VB_PRESKIN = /* @__PURE__ */ Object.freeze([
  Object.freeze({
    arrayStride: 48, stepMode: 'vertex',
    attributes: [
      { shaderLocation: 0, offset: 0, format: 'float32x3' },  // SkinnedOut.curPos.xyz
      { shaderLocation: 1, offset: 16, format: 'float32x3' }, // SkinnedOut.curNorm.xyz
    ],
  }),
  Object.freeze({
    arrayStride: 48, stepMode: 'vertex',
    attributes: [
      { shaderLocation: 2, offset: 24, format: 'float32x2' }, // BaseVert.uv
      { shaderLocation: 3, offset: 32, format: 'float32x4' }, // BaseVert.attr
    ],
  }),
  Object.freeze({
    arrayStride: 16, stepMode: 'vertex',
    attributes: [
      { shaderLocation: 4, offset: 0, format: 'unorm8x4' },   // vCol
      { shaderLocation: 5, offset: 4, format: 'float32x2' },  // uv1
      { shaderLocation: 6, offset: 12, format: 'snorm8x4' },  // tangent
    ],
  }),
]);

const SKIN_TO_BASE_PIPE = {
  pSO: 'pO', pSOCW: 'pOCW', pSC: 'pC', pSD: 'pD', pSCCW: 'pCCW', pSDCW: 'pDCW',
  pSTr: 'pTr', pSTrCW: 'pTrCW', pSTrDS: 'pTrDS', pSTrDSCW: 'pTrDSCW',
  shSO: 'shO', shSOCW: 'shOCW', shSC: 'shC', shSD: 'shD',
  pkS: 'pk', pkSCW: 'pkCW', pkSC: 'pkC',
  gSB: 'gB', gSBCW: 'gBCW', gSF: 'gF', gSFCW: 'gFCW',
};

/**
 * Manages once-per-frame GPU compute pre-skinning buffers and previous-frame joint / instance history
 * for zero-redundancy skinning and exact rg16float raster motion vectors.
 */
export class PreSkinSystem {
  constructor(device) {
    this.device = device;
    const C = GPUShaderStage.COMPUTE;
    this.bgl = device.createBindGroupLayout({
      label: 'pre-skin-bgl',
      entries: [
        { binding: 0, visibility: C, buffer: { type: 'uniform' } },
        { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 5, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 6, visibility: C, buffer: { type: 'storage' } },
      ],
    });
    this.pipeline = device.createComputePipeline({
      label: 'pre-skin-pipe',
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.bgl] }),
      compute: { module: device.createShaderModule({ label: 'pre-skin-wgsl', code: PRE_SKIN_WGSL }), entryPoint: 'cs_pre_skin' },
    });
    this.outBuf = null;
    this.outCapacity = 0;
    this.prevJointBuf = null;
    this.prevJointBytes = 0;
    this.prevInstanceBuf = null;
    this.prevInstanceBytes = 0;
    this.paramsBuf = device.createBuffer({ label: 'pre-skin-params', size: 256 * 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.paramsCap = 32;
    this.hasHistory = false;
    this.dispatchedVerts = 0;
    this.dispatchCount = 0;
    this.preSkinnedDraws = 0;
    this._slotAb = new ArrayBuffer(PRE_SKIN_UNIFORM_BYTES);
    this._slotF = new Float32Array(this._slotAb);
    this._slotU = new Uint32Array(this._slotAb);
    this._drawPipes = new Map();
    this._pipesRef = null;
  }

  ensureOutBuffer(totalVerts) {
    const need = Math.max(64, totalVerts);
    if (this.outBuf && this.outCapacity >= need) return this.outBuf;
    this.outBuf?.destroy();
    this.outCapacity = Math.max(need, this.outCapacity * 2);
    this.outBuf = this.device.createBuffer({
      label: 'pre-skin-out-verts',
      size: this.outCapacity * 48, // 3 x vec4f = 48 B/vert (curPos, curNorm, prevPos)
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_SRC,
    });
    return this.outBuf;
  }

  /** Build/cache a render pipeline consuming pre-skinned `outBuf` (slot 0) + static UV/extra buffers (slots 1, 2) without re-skinning! */
  getDrawPipeline(pipes, pipeKey, rttFormat = null) {
    const baseKey = SKIN_TO_BASE_PIPE[pipeKey];
    if (!baseKey || !pipes?.described?.[baseKey]) return null;
    if (pipes !== this._pipesRef) { this._pipesRef = pipes; this._drawPipes.clear(); }
    const cacheKey = `${baseKey}:${rttFormat ?? ''}:${pipes.traits}`;
    let p = this._drawPipes.get(cacheKey);
    if (p) return p;
    const baseDesc = pipes.described[baseKey]();
    const desc = {
      ...baseDesc,
      label: `preskin:${baseKey}`,
      vertex: { ...baseDesc.vertex, buffers: VB_PRESKIN },
      ...(rttFormat && baseDesc.fragment ? { fragment: { ...baseDesc.fragment, targets: [{ format: rttFormat }] }, multisample: { count: 1 } } : {}),
    };
    p = this.device.createRenderPipeline(desc);
    this._drawPipes.set(cacheKey, p);
    return p;
  }

  /** Draw a skinned item using pre-skinned `outBuf` vertices (zero vertex-stage skinning across shadow/main/pick!). */
  drawItem(pass, it, world, pipes, miBg, rttFormat = null) {
    if (!this.outBuf || !it.sk || it.uniforms) return -1;
    const pipeNames = it.back ? [it.back, it.pipe] : [it.pipe];
    const madePipes = [];
    for (let i = 0; i < pipeNames.length; i++) {
      const mp = this.getDrawPipeline(pipes, pipeNames[i], rttFormat);
      if (!mp) return -1;
      madePipes.push(mp);
    }
    const recs = it.r?.group && !it.r.group.single ? it.r.group.records : [it.r];
    const fmt = it.mesh.indexFormat ?? 'uint32';
    pass.setIndexBuffer(fmt === 'uint16' ? world.indexBuffer16 : world.indexBuffer, fmt);
    pass.setBindGroup(1, miBg);
    pass.setVertexBuffer(1, world.vertexBuffer, it.mesh.baseVertex * 48);
    pass.setVertexBuffer(2, world.extraBuffer, it.mesh.baseVertex * 16);
    let calls = 0;
    for (let pIdx = 0; pIdx < madePipes.length; pIdx++) {
      pass.setPipeline(madePipes[pIdx]);
      for (let i = 0; i < recs.length; i++) {
        const rec = recs[i];
        if (rec.preSkinOffset == null || rec.slot < 0) continue;
        pass.setVertexBuffer(0, this.outBuf, rec.preSkinOffset * 48);
        pass.drawIndexed(it.mesh.count, 1, it.mesh.firstIndex, 0, rec.slot);
        calls++;
      }
    }
    this.preSkinnedDraws += calls;
    return calls;
  }

  /** Snapshot current joint & instance buffers at end of frame so next frame has exact previous transforms. */
  snapshotHistory(enc, jointBuf, instanceBuf) {
    if (jointBuf && jointBuf.size > 0) {
      if (!this.prevJointBuf || this.prevJointBytes < jointBuf.size) {
        this.prevJointBuf?.destroy();
        this.prevJointBytes = jointBuf.size;
        this.prevJointBuf = this.device.createBuffer({ label: 'pre-skin-prev-joints', size: jointBuf.size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      }
      enc.copyBufferToBuffer(jointBuf, 0, this.prevJointBuf, 0, jointBuf.size);
    }
    if (instanceBuf && instanceBuf.size > 0) {
      if (!this.prevInstanceBuf || this.prevInstanceBytes < instanceBuf.size) {
        this.prevInstanceBuf?.destroy();
        this.prevInstanceBytes = instanceBuf.size;
        this.prevInstanceBuf = this.device.createBuffer({ label: 'pre-skin-prev-inst', size: instanceBuf.size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      }
      enc.copyBufferToBuffer(instanceBuf, 0, this.prevInstanceBuf, 0, instanceBuf.size);
    }
    this.hasHistory = true;
  }

  /** Dispatch once-per-frame pre-skinning compute pass for all active skinned records in `world`. */
  dispatch(enc, world, tsWrites = null) {
    const skinned = world?.skinned;
    if (!skinned?.length || !world.skinBuffer || !world.joints?.buffer) { this.dispatchedVerts = 0; return 0; }
    let totalVerts = 0;
    for (const r of skinned) totalVerts += r.mesh.vertices;
    this.ensureOutBuffer(totalVerts);
    if (skinned.length > this.paramsCap) {
      this.paramsBuf.destroy();
      this.paramsCap = Math.max(skinned.length, this.paramsCap * 2);
      this.paramsBuf = this.device.createBuffer({ label: 'pre-skin-params', size: this.paramsCap * 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    }
    const d = this.device, morphBuf = world.morphBuffer ?? world.joints.buffer;
    const prevJ = this.prevJointBuf ?? world.joints.buffer;
    const hasPrev = this.hasHistory && Boolean(this.prevJointBuf) ? 1 : 0;
    const pass = enc.beginComputePass({ label: 'pre-skin-compute', ...(tsWrites ?? {}) });
    pass.setPipeline(this.pipeline);
    let outBase = 0;
    const slotAb = this._slotAb, slotF = this._slotF, slotU = this._slotU;
    for (let i = 0; i < skinned.length; i++) {
      const r = skinned[i], vc = r.mesh.vertices;
      if (r.morphSlot >= 0) {
        const metaOff = (r.morphSlot * 256) / 4;
        slotF.set(world.morphMeta.f32.subarray(metaOff, metaOff + 8), 0);
        slotU.set(world.morphMeta.u32.subarray(metaOff + 8, metaOff + 16), 8);
        slotU[18] = world.morphMeta.u32[metaOff + 16] ?? 0;
      } else {
        slotU.fill(0, 0, 16);
        slotU[18] = 0;
      }
      slotU[16] = vc; slotU[17] = r.mesh.baseVertex; slotU[19] = r.mesh.morphAt ?? 0;
      slotU[20] = outBase; slotU[21] = r.skin.joints; slotU[22] = hasPrev; slotU[23] = 0;
      d.queue.writeBuffer(this.paramsBuf, i * 256, slotAb);
      const jOff = r.skin.at * 256, jSize = Math.max(64, r.skin.joints * 64);
      const prevOff = (jOff + jSize <= prevJ.size) ? jOff : 0;
      const prevSize = Math.max(64, Math.min(jSize, prevJ.size - prevOff));
      const bg = d.createBindGroup({
        layout: this.bgl,
        entries: [
          { binding: 0, resource: { buffer: this.paramsBuf, offset: i * 256, size: PRE_SKIN_UNIFORM_BYTES } },
          { binding: 1, resource: { buffer: world.vertexBuffer } },
          { binding: 2, resource: { buffer: world.skinBuffer } },
          { binding: 3, resource: { buffer: world.joints.buffer, offset: jOff, size: jSize } },
          { binding: 4, resource: { buffer: prevJ, offset: prevOff, size: prevSize } },
          { binding: 5, resource: { buffer: morphBuf } },
          { binding: 6, resource: { buffer: this.outBuf } },
        ],
      });
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(vc / 64), 1, 1);
      r.preSkinOffset = outBase;
      outBase += vc;
    }
    pass.end();
    this.dispatchedVerts = totalVerts;
    this.dispatchCount++;
    return skinned.length;
  }

  destroy() {
    for (const b of [this.outBuf, this.prevJointBuf, this.prevInstanceBuf, this.paramsBuf]) {
      try { b?.destroy(); } catch { /* gone with device */ }
    }
    this._drawPipes.clear();
    this.outBuf = this.prevJointBuf = this.prevInstanceBuf = this.paramsBuf = null;
  }
}

/**
 * Fragment RENDER_ATTACHMENT pass emitting unjittered rg16float raster motion vectors for rigid,
 * wind-swayed, and skinned objects (strictly WebGPU 1.0 legal — zero STORAGE_BINDING on rg16float!).
 */
export class MotionVectorPass {
  constructor(device, frameMatBgl, vbLayouts, depthFormat = 'depth32float') {
    this.device = device;
    this.depthFormat = depthFormat;
    this._vbLayouts = vbLayouts;
    const VF = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
    this.g1Bgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: VF, buffer: { type: 'uniform' } },
      ],
    });
    this._pl = device.createPipelineLayout({ bindGroupLayouts: [frameMatBgl, this.g1Bgl] });
    this._mod = device.createShaderModule({ code: MOTION_VECTORS_WGSL });
    this._pipes = new Map();
    this.pipeline = this._getPipeline(false, depthFormat);
    this.uniBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.uniF = new Float32Array(4);
    this.prevTime = 0;
  }

  _getPipeline(dynamic, depthFormat) {
    const key = `${dynamic ? 1 : 0}:${depthFormat}`;
    let p = this._pipes.get(key);
    if (!p) {
      const buffers = dynamic
        ? [...this._vbLayouts, { arrayStride: 12, stepMode: 'vertex', attributes: [{ shaderLocation: 7, offset: 0, format: 'float32x3' }] }]
        : this._vbLayouts;
      p = this.device.createRenderPipeline({
        layout: this._pl,
        vertex: { module: this._mod, entryPoint: dynamic ? 'vs_motion_dynamic' : 'vs_motion_rigid', buffers },
        fragment: { module: this._mod, entryPoint: 'fs_motion_vec', targets: [{ format: 'rg16float' }] },
        primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' },
        depthStencil: { format: depthFormat, depthWriteEnabled: false, depthCompare: 'greater-equal' },
      });
      this._pipes.set(key, p);
    }
    return p;
  }

  encode(enc, { motionView, depthView, depthFormat = this.depthFormat, frameMatBg, world, prevInstanceBuf, time, jitterX = 0, jitterY = 0 }) {
    if (!motionView || !depthView || !world?.lists?.main?.length) return 0;
    this.uniF[0] = this.prevTime; this.uniF[1] = jitterX; this.uniF[2] = jitterY; this.uniF[3] = 0;
    this.device.queue.writeBuffer(this.uniBuf, 0, this.uniF);
    this.prevTime = time;
    const prevBuf = prevInstanceBuf ?? world.instances.buffer;
    const bg1 = this.device.createBindGroup({
      layout: this.g1Bgl,
      entries: [
        { binding: 0, resource: { buffer: world.instances.buffer } },
        { binding: 1, resource: { buffer: prevBuf } },
        { binding: 2, resource: { buffer: this.uniBuf } },
      ],
    });
    const stFmt = depthFormat === 'depth24plus-stencil8';
    const p = enc.beginRenderPass({
      colorAttachments: [{ view: motionView, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }],
      depthStencilAttachment: { view: depthView, depthLoadOp: 'load', depthStoreOp: 'store', ...(stFmt ? { stencilReadOnly: true } : null) },
    });
    const rigidPipe = this._getPipeline(false, depthFormat);
    let curPipe = rigidPipe, curFmt = null, dynBound = false;
    p.setPipeline(rigidPipe);
    p.setBindGroup(0, frameMatBg);
    p.setBindGroup(1, bg1);
    p.setVertexBuffer(0, world.vertexBuffer);
    p.setVertexBuffer(1, world.extraBuffer);
    let calls = 0;
    for (const it of world.lists.main) {
      if (!it.n || it.sk || it.pipe === 'pLine' || it.pipe === 'pLineStrip') continue;
      const fmt = it.mesh.indexFormat ?? 'uint32';
      if (fmt !== curFmt) { curFmt = fmt; p.setIndexBuffer(fmt === 'uint16' ? world.indexBuffer16 : world.indexBuffer, fmt); }
      if (it.mesh.prevPosBuf) {
        const dp = this._getPipeline(true, depthFormat);
        if (curPipe !== dp) { curPipe = dp; p.setPipeline(dp); }
        p.setVertexBuffer(0, world.vertexBuffer, it.mesh.baseVertex * 48);
        p.setVertexBuffer(1, world.extraBuffer, it.mesh.baseVertex * 16);
        p.setVertexBuffer(2, it.mesh.prevPosBuf);
        dynBound = true;
        p.drawIndexed(it.mesh.count, it.n, it.mesh.firstIndex, 0, it.first);
      } else {
        if (curPipe !== rigidPipe) { curPipe = rigidPipe; p.setPipeline(rigidPipe); }
        if (dynBound) { p.setVertexBuffer(0, world.vertexBuffer); p.setVertexBuffer(1, world.extraBuffer); dynBound = false; }
        p.drawIndexed(it.mesh.count, it.n, it.mesh.firstIndex, it.mesh.baseVertex, it.first);
      }
      calls++;
    }
    p.end();
    return calls;
  }

  destroy() { try { this.uniBuf?.destroy(); } catch { /* gone with device */ } }
}
