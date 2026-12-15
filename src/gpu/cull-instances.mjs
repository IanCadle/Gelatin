// @gelatin/engine/gpu/cull-instances — Automatic GPU Frustum + Hi-Z Culling & drawIndexedIndirect Batching for normal scene meshes
// Strictly baseline WebGPU 1.0 (<= 4 storage buffers, <= 1 sampled depth texture).
import { G0_FM, COMMON_WGSL, SHD_OPAQUE_COMMON_WGSL, PBR_GROUP0_BINDINGS_WGSL, V_COL, MESH_VSOUT, PBR_FS, PBR_FS_DIRECT } from './shaders-core.mjs';

export const CULL_INST_UNIFORM_BYTES = 192; // 6 planes (96) + prevViewProj (64) + params vec4u (16) + extra vec4f (16)

export const CULL_INSTANCES_WGSL = `struct RenderInstanceGpu{m0:vec4f,m1:vec4f,m2:vec4f,ids:vec4u};
struct InstanceCullMeta{sphere:vec4f,info:vec4u};
struct CullUniform{planes:array<vec4f,6>,prevViewProj:mat4x4f,params:vec4u,screen:vec4f};
@group(0)@binding(0)var<uniform>u:CullUniform;
@group(0)@binding(1)var<storage,read>instances:array<RenderInstanceGpu>;
@group(0)@binding(2)var<storage,read>bounds:array<InstanceCullMeta>;
@group(0)@binding(3)var<storage,read_write>visibleSlots:array<u32>;
@group(0)@binding(4)var<storage,read_write>indirectArgs:array<atomic<u32>>;
@group(0)@binding(5)var prevDepth:texture_depth_2d;
@compute @workgroup_size(64,1,1)fn cs_cull_instances(@builtin(global_invocation_id)g:vec3u){
  let idx=g.x;if(idx>=u.params.x){return;}
  let bm=bounds[idx];let slot=bm.info.y;
  let inst=instances[slot];
  if((inst.ids.z&1u)==0u){return;}
  // Transform local bounding sphere center & max-axis scale directly from live instance matrix (stays valid across live transforms).
  let lc=vec4f(bm.sphere.xyz,1.0);
  let wc=vec3f(dot(inst.m0,lc),dot(inst.m1,lc),dot(inst.m2,lc));
  let sx=length(inst.m0.xyz);let sy=length(inst.m1.xyz);let sz=length(inst.m2.xyz);
  let wr=max(bm.sphere.w*max(sx,max(sy,sz)),0.05);
  for(var p=0u;p<6u;p++){if(dot(u.planes[p].xyz,wc)+u.planes[p].w<-wr){return;}}
  // Conservative reversed-Z Hi-Z occlusion check against previous frame resolved depth when valid.
  if(u.params.y!=0u){
    let pc=u.prevViewProj*vec4f(wc,1.0);
    if(pc.w>wr+0.1){
      let iw=1.0/pc.w;
      let su=vec2f(pc.x*iw*0.5+0.5,0.5-pc.y*iw*0.5);
      if(su.x>0.02&&su.x<0.98&&su.y>0.02&&su.y<0.98){
        let projR=clamp((wr*u.screen.z)/max(pc.w-wr,0.1),0.002,0.25);
        let mn=clamp(vec2i((su-vec2f(projR))*u.screen.xy),vec2i(0),vec2i(u.screen.xy)-vec2i(1));
        let mx=clamp(vec2i((su+vec2f(projR))*u.screen.xy),vec2i(0),vec2i(u.screen.xy)-vec2i(1));
        let d0=textureLoad(prevDepth,mn,0);
        let d1=textureLoad(prevDepth,vec2i(mx.x,mn.y),0);
        let d2=textureLoad(prevDepth,vec2i(mn.x,mx.y),0);
        let d3=textureLoad(prevDepth,mx,0);
        let dc=textureLoad(prevDepth,(mn+mx)/2,0);
        let occMin=min(min(min(d0,d1),min(d2,d3)),dc);
        // Reversed-Z: larger depth = nearer. Only cull if nearest sphere point is strictly behind farthest occluder.
        let nearZ=(pc.z+wr*0.5)*iw;
        if(occMin>1e-5&&nearZ<occMin-0.002){return;}
      }
    }
  }
  let batch=bm.info.x;let base=bm.info.z;
  let local=atomicAdd(&indirectArgs[batch*5u+1u],1u);
  visibleSlots[base+local]=slot;
}`;

const G1_CULLED = `@group(1)@binding(0)var<storage,read>instances:array<RenderInstanceGpu>;@group(1)@binding(1)var<storage,read>visibleSlots:array<u32>;@group(1)@binding(2)var<uniform>u_batch:vec4u;`;
const PBR_CULLED_VS = `${V_COL}@vertex fn vs_pbr_mesh_culled(v:VertexInCol,@builtin(instance_index)ii:u32)->MeshVsOut{
  let n=instances[visibleSlots[u_batch.x+ii]];
  let m=materials[n.ids.y];
  let wp=wSway(xPos(n,v.position),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame);
  let lc=vec3f(-v.position.z,0.0,v.position.x);
  let isd=select(-2.0,0.0,(n.ids.z&4u)!=0u);
  return MeshVsOut(u_frame.viewProj*vec4f(wp,1.0),wp,xNrm(n,v.normal),v.uv,v.attr,vec3f(dot(n.m0.xyz,lc),dot(n.m1.xyz,lc),dot(n.m2.xyz,lc)),n.ids.y,n.ids.w,isd,v.vCol,v.uv1,xTan(n,v.tangent));
}`;

export const PBR_MESH_CULLED_WGSL = `${COMMON_WGSL}${PBR_GROUP0_BINDINGS_WGSL}${G1_CULLED}${PBR_FS}${PBR_CULLED_VS}`;
export const PBR_MESH_CULLED_DIRECT_WGSL = `${COMMON_WGSL}${PBR_GROUP0_BINDINGS_WGSL}${G1_CULLED}${PBR_FS_DIRECT}${PBR_CULLED_VS}`;
export const DEPTH_PREPASS_CULLED_WGSL = `${SHD_OPAQUE_COMMON_WGSL}${G0_FM}${G1_CULLED}${V_COL}
@vertex fn vs_depth_culled(v:VertexInCol,@builtin(instance_index)ii:u32)->@builtin(position)vec4f{
  let n=instances[visibleSlots[u_batch.x+ii]];
  let m=materials[n.ids.y];
  let wp=wSway(xPos(n,v.position),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame);
  return u_frame.viewProj*vec4f(wp,1.0);
}`;

/**
 * Manages GPU frustum + Hi-Z culling and `drawIndexedIndirect` command generation for normal static opaque mesh batches.
 */
export class InstanceCuller {
  constructor(device, mainSceneLayout, scLayout, msaa, swapFormat, onReady = null) {
    this.device = device;
    this.disposed = false;
    this.msaa = msaa;
    this.swapFormat = swapFormat;
    this.mainSceneLayout = mainSceneLayout;
    this._onReady = onReady;
    const C = GPUShaderStage.COMPUTE, V = GPUShaderStage.VERTEX;
    // Dynamic-offset batch base uniform keeps indirect firstInstance === 0 (100% baseline WebGPU 1.0 legal without indirect-first-instance!).
    this.drawBgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: V, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: V, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: V, buffer: { type: 'uniform', hasDynamicOffset: true } },
      ],
    });
    this.bgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: C, buffer: { type: 'uniform' } },
        { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: C, buffer: { type: 'storage' } },
        { binding: 4, visibility: C, buffer: { type: 'storage' } },
        { binding: 5, visibility: C, texture: { sampleType: 'depth', viewDimension: '2d' } },
      ],
    });
    this.cullPipe = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.bgl] }),
      compute: { module: device.createShaderModule({ code: CULL_INSTANCES_WGSL }), entryPoint: 'cs_cull_instances' },
    });
    this.uniformBuf = device.createBuffer({ size: CULL_INST_UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this._uniData = new ArrayBuffer(CULL_INST_UNIFORM_BYTES);
    this._uniF = new Float32Array(this._uniData);
    this._uniU = new Uint32Array(this._uniData);
    this.fallbackDepth = device.createTexture({ size: [1, 1, 1], format: 'depth32float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT });
    this.fallbackDepthView = this.fallbackDepth.createView();

    this.boundsBuf = this.visibleBuf = this.indirectArgsBuf = this.indirectResetBuf = this.batchOffsetBuf = null;
    this.cullBg = this.drawBg = null;
    this._boundInstBuf = null;
    this._boundDepthView = null;
    this.totalInstances = 0;
    this.batches = [];
    this.capInstances = 0;
    this.capBatches = 0;
    this._drawPipes = new Map();
    this._depthPipes = new Map();
    this._pendingDraw = new Map();
    this._pendingDepth = new Map();
    this._drawMod = null;
    this._drawModDirect = null;
    this._depthMod = null;
    this._drawLayout = null;
  }

  /** Lazily compile a vertex-only depth-prepass pipeline asynchronously (zero sync main-thread stall!). */
  getDepthPipeline(baseKey) {
    if (baseKey === 'pC' || baseKey === 'pCCW') return null;
    const p = this._depthPipes.get(baseKey);
    if (p) return p;
    if (this._pendingDepth.has(baseKey)) return null;
    const mod = (this._depthMod ??= this.device.createShaderModule({ code: DEPTH_PREPASS_CULLED_WGSL }));
    const cw = baseKey.endsWith('CW');
    const twoSided = baseKey === 'pD' || baseKey === 'pDCW';
    const layout = (this._drawLayout ??= this.device.createPipelineLayout({ bindGroupLayouts: [this.mainSceneLayout, this.drawBgl] }));
    const desc = {
      layout,
      vertex: {
        module: mod,
        entryPoint: 'vs_depth_culled',
        buffers: [
          { arrayStride: 48, stepMode: 'vertex', attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'float32x3' }, { shaderLocation: 2, offset: 24, format: 'float32x2' }, { shaderLocation: 3, offset: 32, format: 'float32x4' }] },
          { arrayStride: 16, stepMode: 'vertex', attributes: [{ shaderLocation: 4, offset: 0, format: 'unorm8x4' }, { shaderLocation: 5, offset: 4, format: 'float32x2' }, { shaderLocation: 6, offset: 12, format: 'snorm8x4' }] },
        ],
      },
      primitive: { topology: 'triangle-list', cullMode: twoSided ? 'none' : 'back', frontFace: cw ? 'cw' : 'ccw' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater-equal' },
      multisample: { count: this.msaa },
    };
    if (typeof this.device.createRenderPipelineAsync === 'function') {
      const prom = this.device.createRenderPipelineAsync(desc).then((made) => {
        if (!this.disposed) { this._depthPipes.set(baseKey, made); this._onReady?.(); }
      }, () => { /* skipped if shader unavailable */ }).finally(() => this._pendingDepth.delete(baseKey));
      this._pendingDepth.set(baseKey, prom);
      return null;
    }
    const made = this.device.createRenderPipeline(desc);
    this._depthPipes.set(baseKey, made);
    return made;
  }

  /** Lazily compile a culled draw pipeline asynchronously (always includes G4_HDRI:1 so setHDRI() never recompiles!). */
  getDrawPipeline(baseKey, direct = false, constants = null, traitsKey = -1, depthWrite = true) {
    const cutout = baseKey === 'pC' || baseKey === 'pCCW';
    const dw = depthWrite || cutout;
    const effTraits = traitsKey >= 0 ? (traitsKey & ~8) : -1;
    const effConsts = constants ? { ...constants, G4_HDRI: 0 } : null;
    const k = effTraits >= 0 ? `${baseKey}:${direct ? 1 : 0}:${dw ? 1 : 0}:${effTraits}` : `${baseKey}:${direct ? 1 : 0}:${dw ? 1 : 0}:${effConsts ? JSON.stringify(effConsts) : ''}`;
    const p = this._drawPipes.get(k);
    if (p) return p;
    if (this._pendingDraw.has(k)) return null;
    const mod = direct
      ? (this._drawModDirect ??= this.device.createShaderModule({ code: PBR_MESH_CULLED_DIRECT_WGSL }))
      : (this._drawMod ??= this.device.createShaderModule({ code: PBR_MESH_CULLED_WGSL }));
    const cw = baseKey.endsWith('CW');
    const twoSided = cutout || baseKey === 'pD' || baseKey === 'pDCW';
    const entryPoint = direct ? (cutout ? 'fs_pbr_cutout_direct' : 'fs_pbr_direct') : (cutout ? 'fs_pbr_cutout' : 'fs_pbr');
    const layout = (this._drawLayout ??= this.device.createPipelineLayout({ bindGroupLayouts: [this.mainSceneLayout, this.drawBgl] }));
    const desc = {
      layout,
      vertex: {
        module: mod,
        entryPoint: 'vs_pbr_mesh_culled',
        buffers: [
          { arrayStride: 48, stepMode: 'vertex', attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'float32x3' }, { shaderLocation: 2, offset: 24, format: 'float32x2' }, { shaderLocation: 3, offset: 32, format: 'float32x4' }] },
          { arrayStride: 16, stepMode: 'vertex', attributes: [{ shaderLocation: 4, offset: 0, format: 'unorm8x4' }, { shaderLocation: 5, offset: 4, format: 'float32x2' }, { shaderLocation: 6, offset: 12, format: 'snorm8x4' }] },
        ],
      },
      fragment: {
        module: mod,
        entryPoint,
        targets: [{ format: direct ? this.swapFormat : 'rgba16float' }],
        ...(effConsts ? { constants: effConsts } : {}),
      },
      primitive: { topology: 'triangle-list', cullMode: twoSided ? 'none' : 'back', frontFace: cw ? 'cw' : 'ccw' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: dw, depthCompare: 'greater-equal' },
      multisample: { count: this.msaa },
    };
    if (typeof this.device.createRenderPipelineAsync === 'function') {
      const prom = this.device.createRenderPipelineAsync(desc).then((made) => {
        if (!this.disposed) { this._drawPipes.set(k, made); this._onReady?.(); }
      }, () => { /* skipped if shader unavailable */ }).finally(() => this._pendingDraw.delete(k));
      this._pendingDraw.set(k, prom);
      return null;
    }
    const made = this.device.createRenderPipeline(desc);
    this._drawPipes.set(k, made);
    return made;
  }

  /** Warm active culled pipelines asynchronously and return true only once all needed draw pipelines are compiled. */
  warmAndReady(direct = false, constants = null, traitsKey = -1, depthWrite = true) {
    if (!this.batches.length) return false;
    let allReady = true;
    const seen = new Set();
    for (let i = 0; i < this.batches.length; i++) {
      const pk = this.batches[i].item.pipe;
      if (seen.has(pk)) continue;
      seen.add(pk);
      const p = this.getDrawPipeline(pk, direct, constants, traitsKey, depthWrite)
        ?? (!depthWrite ? this.getDrawPipeline(pk, direct, constants, traitsKey, true) : null);
      if (!p) allReady = false;
    }
    return allReady;
  }

  /** Rebuild compact batch & per-instance bounds metadata when scene draw lists change. */
  syncBatches(items, instanceBuffer) {
    const eligible = [];
    let total = 0;
    for (const it of items) {
      if (it.sk || it.uniforms || it.back || !it.n) continue;
      if (!/^p(O|C|D)(CW)?$/.test(it.pipe)) continue;
      eligible.push({ item: it, base: total, count: it.n });
      total += it.n;
    }
    this.batches = eligible;
    this.totalInstances = total;
    if (!total || !eligible.length) return false;

    const d = this.device, { STORAGE, INDIRECT, COPY_DST, COPY_SRC } = GPUBufferUsage;
    let rebind = instanceBuffer !== this._boundInstBuf;
    if (total > this.capInstances) {
      this.boundsBuf?.destroy(); this.visibleBuf?.destroy();
      this.capInstances = Math.max(256, Math.ceil(total * 1.5));
      this.boundsBuf = d.createBuffer({ size: this.capInstances * 32, usage: STORAGE | COPY_DST });
      this.visibleBuf = d.createBuffer({ size: this.capInstances * 4, usage: STORAGE });
      rebind = true;
    }
    if (eligible.length > this.capBatches) {
      this.indirectArgsBuf?.destroy(); this.indirectResetBuf?.destroy(); this.batchOffsetBuf?.destroy();
      this.capBatches = Math.max(32, Math.ceil(eligible.length * 1.5));
      this.indirectArgsBuf = d.createBuffer({ size: this.capBatches * 20, usage: INDIRECT | STORAGE | COPY_DST });
      this.indirectResetBuf = d.createBuffer({ size: this.capBatches * 20, usage: COPY_SRC | COPY_DST });
      this.batchOffsetBuf = d.createBuffer({ size: this.capBatches * 256, usage: GPUBufferUsage.UNIFORM | COPY_DST });
      rebind = true;
    }

    const bArr = new ArrayBuffer(total * 32), bF = new Float32Array(bArr), bU = new Uint32Array(bArr);
    const reset = new Uint32Array(eligible.length * 5);
    const batchOff = new Uint32Array(eligible.length * 64);
    let cursor = 0;
    for (let bi = 0; bi < eligible.length; bi++) {
      const { item: it, base, count } = eligible[bi];
      const { center, radius } = it.mesh.bounds;
      reset[bi * 5] = it.mesh.count;
      reset[bi * 5 + 1] = 0; // instanceCount reset to 0 before compute cull
      reset[bi * 5 + 2] = it.mesh.firstIndex;
      reset[bi * 5 + 3] = it.mesh.baseVertex;
      reset[bi * 5 + 4] = 0; // MUST be 0 in baseline WebGPU 1.0 (base passed via dynamic u_batch.x!)
      batchOff[bi * 64] = base;
      for (let k = 0; k < count; k++) {
        const o = cursor * 8;
        bF[o] = center[0]; bF[o + 1] = center[1]; bF[o + 2] = center[2]; bF[o + 3] = radius;
        bU[o + 4] = bi; bU[o + 5] = it.first + k; bU[o + 6] = base; bU[o + 7] = 0;
        cursor++;
      }
    }
    d.queue.writeBuffer(this.boundsBuf, 0, bArr);
    d.queue.writeBuffer(this.indirectResetBuf, 0, reset);
    d.queue.writeBuffer(this.batchOffsetBuf, 0, batchOff);
    this._boundInstBuf = instanceBuffer;
    if (rebind) {
      this._boundDepthView = null;
      this.drawBg = d.createBindGroup({
        layout: this.drawBgl,
        entries: [
          { binding: 0, resource: { buffer: instanceBuffer } },
          { binding: 1, resource: { buffer: this.visibleBuf } },
          { binding: 2, resource: { buffer: this.batchOffsetBuf, offset: 0, size: 16 } },
        ],
      });
    }
    return true;
  }

  /** Encode compute frustum + Hi-Z cull pass into `encoder`. */
  dispatch(encoder, frustumPlanes, prevViewProj, depthView, hasHiZ, width, height, fovY) {
    if (!this.totalInstances || !this.batches.length) return;
    const dv = depthView ?? this.fallbackDepthView;
    if (dv !== this._boundDepthView || !this.cullBg) {
      this._boundDepthView = dv;
      this.cullBg = this.device.createBindGroup({
        layout: this.bgl,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf } },
          { binding: 1, resource: { buffer: this._boundInstBuf } },
          { binding: 2, resource: { buffer: this.boundsBuf } },
          { binding: 3, resource: { buffer: this.visibleBuf } },
          { binding: 4, resource: { buffer: this.indirectArgsBuf } },
          { binding: 5, resource: dv },
        ],
      });
    }
    this._uniF.set(frustumPlanes, 0);
    this._uniF.set(prevViewProj, 24);
    this._uniU[40] = this.totalInstances;
    this._uniU[41] = hasHiZ && depthView ? 1 : 0;
    this._uniU[42] = width;
    this._uniU[43] = height;
    const cotHalf = 1 / Math.max(Math.tan((fovY || 0.84) * 0.5), 0.1);
    this._uniF[44] = width; this._uniF[45] = height; this._uniF[46] = cotHalf; this._uniF[47] = 0;
    this.device.queue.writeBuffer(this.uniformBuf, 0, this._uniData);

    encoder.copyBufferToBuffer(this.indirectResetBuf, 0, this.indirectArgsBuf, 0, this.batches.length * 20);
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.cullPipe);
    pass.setBindGroup(0, this.cullBg);
    pass.dispatchWorkgroups(Math.ceil(this.totalInstances / 64), 1, 1);
    pass.end();
  }

  /** Encode indirect main opaque/cutout draw calls (with front-to-back sort under > 8 lights) plus non-culled items. */
  drawMain(pass, { world, mainList, pipes, isDirect, depthWrite = true, useF2B = false, eye, rteOrigin, order, dists, consts, drawFallback }) {
    const nonCulled = [];
    const culledItems = new Set(this.batches.map((b) => b.item));
    for (const it of mainList) if (!culledItems.has(it)) nonCulled.push(it);
    pass.setVertexBuffer(0, world.vertexBuffer);
    pass.setVertexBuffer(1, world.extraBuffer);
    pass.setIndexBuffer(world.indexBuffer, 'uint32');
    const nb = this.batches.length, traitsKey = pipes.traits;
    if (useF2B && nb > 1) {
      const ex = eye[0] + rteOrigin[0], ey = eye[1] + rteOrigin[1], ez = eye[2] + rteOrigin[2];
      order.length = nb; dists.length = nb;
      for (let bi = 0; bi < nb; bi++) {
        order[bi] = bi;
        const it = this.batches[bi].item, recs = it.r?.group?.records;
        let best = 1e9;
        if (recs && recs.length > 0 && recs.length <= 64) {
          for (let k = 0; k < recs.length; k++) {
            const rc = recs[k], c = rc.center;
            const d = Math.hypot(c[0] - ex, c[1] - ey, c[2] - ez) + rc.radius * 0.5;
            if (d < best) best = d;
          }
        } else if (it.r) {
          const c = it.r.center;
          best = Math.hypot(c[0] - ex, c[1] - ey, c[2] - ez) + it.r.radius * 0.5;
        }
        dists[bi] = best;
      }
      order.sort((a, b) => dists[a] - dists[b]);
    }
    let curPipe = null, n = 0;
    for (let k = 0; k < nb; k++) {
      const bi = useF2B && nb > 1 ? order[k] : k;
      const b = this.batches[bi];
      const p = this.getDrawPipeline(b.item.pipe, isDirect, consts, traitsKey, depthWrite)
        ?? (!depthWrite ? this.getDrawPipeline(b.item.pipe, isDirect, consts, traitsKey, true) : null);
      if (!p) continue;
      if (p !== curPipe) { curPipe = p; pass.setPipeline(p); }
      pass.setBindGroup(1, this.drawBg, [bi * 256]);
      pass.drawIndexedIndirect(this.indirectArgsBuf, bi * 20);
      n++;
    }
    if (nonCulled.length) n += drawFallback(pass, nonCulled, isDirect);
    return n;
  }

  /** Encode indirect vertex-only opaque depth Z-prepass for culled batches. */
  drawDepthPrepass(zEnc, depthView, world, mainSceneGroup) {
    const nb = this.batches.length;
    let hasOpaque = false;
    for (let bi = 0; bi < nb; bi++) if (this.getDepthPipeline(this.batches[bi].item.pipe)) { hasOpaque = true; break; }
    if (!hasOpaque) return 0;
    const zp = zEnc.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view: depthView, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' } });
    zp.setBindGroup(0, mainSceneGroup);
    zp.setVertexBuffer(0, world.vertexBuffer);
    zp.setVertexBuffer(1, world.extraBuffer);
    zp.setIndexBuffer(world.indexBuffer, 'uint32');
    let curP = null, zc = 0;
    for (let bi = 0; bi < nb; bi++) {
      const dp = this.getDepthPipeline(this.batches[bi].item.pipe);
      if (!dp) continue;
      if (dp !== curP) { curP = dp; zp.setPipeline(dp); }
      zp.setBindGroup(1, this.drawBg, [bi * 256]);
      zp.drawIndexedIndirect(this.indirectArgsBuf, bi * 20);
      zc++;
    }
    zp.end();
    return zc;
  }

  destroy() {
    if (this.disposed) return;
    this.disposed = true;
    for (const r of [this.uniformBuf, this.boundsBuf, this.visibleBuf, this.indirectArgsBuf, this.indirectResetBuf, this.batchOffsetBuf, this.fallbackDepth]) {
      try { r?.destroy(); } catch { /* went with the device */ }
    }
    this._drawPipes.clear();
    this._depthPipes.clear();
  }
}
