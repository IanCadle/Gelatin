// @gelatin/engine/gpu/pre-skin — Lazy Once-Per-Frame Ping-Pong Compute Pre-Skinning (2x48 B {pos,norm,tan}) + rg16float Motion Vectors
// Zero bytes in eager @gelatin/engine/gpu boot bundle; strictly WebGPU 1.0 legal (<= 8 storage buffers, <= 128 MiB slices,
// RangeAllocator stable slots across hides/adds/removes, deformed Gram-Schmidt tangent at loc 6, defineMaterial + custom render states).
import { warnOnce } from '../core/index.mjs';
import { COMMON_WGSL, G0_F, G0_FM, G1_I, V_COL } from './shaders-core.mjs';
import { traitBits, traitConstants, filterStageConstants, clipShadowPipe } from './pbr-include.mjs';
import { RangeAllocator } from './scene-records.mjs';
import { bindPipelineGroups23, hasCustomRenderState, resolveBlendState } from './pipelines.mjs';

export const PRE_SKIN_UNIFORM_BYTES = 112; // 7 x vec4
export const MAX_SLAB_BYTES = 134217728;   // 128 MiB WebGPU 1.0 baseline maxStorageBufferBindingSize
export const PRE_SKIN_LAYOUT = /* @__PURE__ */ Object.freeze({ strideBytes: 48, posOffset: 0, normOffset: 16, tanOffset: 32, version: 1 });
const KHR_EXT_BIT = traitBits({ KHR_EXT: true });
const TRIM_FS_RE = /^fs_(pbr|sky|meshlet|glass|wboit_accum|shadow_catcher)/;

const isPow2 = (n) => Number.isSafeInteger(n) && n > 0 && (n & (n - 1)) === 0;
function gcd(a, b) { let x = Math.abs(a | 0), y = Math.abs(b | 0); while (y) { const t = x % y; x = y; y = t; } return x || 1; }
function sliceBuf(bufSize, rawElemStart, elemCount, strideBytes, maxBind, align, label) {
  if (!Number.isSafeInteger(bufSize) || bufSize < 0 || !Number.isSafeInteger(rawElemStart) || rawElemStart < 0 || !Number.isSafeInteger(elemCount) || elemCount < 0 || !Number.isSafeInteger(strideBytes) || strideBytes <= 0 || !isPow2(align) || align < 4 || !Number.isSafeInteger(maxBind) || maxBind < 4) {
    throw new RangeError(`[Gelatin] Invalid GPU storage slice parameters for "${label}".`);
  }
  const step = (align / gcd(align, strideBytes)) * strideBytes;
  const rawStart = rawElemStart * strideBytes;
  const rawEnd = (rawElemStart + Math.max(1, elemCount)) * strideBytes;
  if (rawEnd > bufSize) {
    throw new RangeError(`[Gelatin] GPU storage slice for "${label}" [${rawStart}..${rawEnd}] exceeds buffer size (${bufSize} bytes).`);
  }
  const offset = Math.floor(rawStart / step) * step;
  const need = Math.ceil((rawEnd - offset) / 4) * 4;
  if (need > maxBind) {
    throw new RangeError(`[Gelatin] GPU storage slice for "${label}" requires ${need} bytes, exceeding 128 MiB binding limit (${maxBind} bytes).`);
  }
  if (offset + need > bufSize) {
    throw new RangeError(`[Gelatin] GPU storage slice for "${label}" [${offset}..${offset + need}] exceeds buffer size (${bufSize} bytes).`);
  }
  return { offset, size: Math.min(bufSize - offset, Math.max(16, need)), relIndex: rawElemStart - (offset / strideBytes) };
}

// Baseline WebGPU 1.0 compute pre-skinning (1 uniform + 6 storage buffers <= 8).
// Outputs 48 B/vert { pos, norm, tan } (Gram-Schmidt re-orthogonalized tangent + handedness) into ping-pong outCur!
export const PRE_SKIN_WGSL = `struct PreSkinParams{
  morphWeights0:vec4f, morphWeights1:vec4f,
  morphIndices0:vec4u, morphIndices1:vec4u,
  counts:vec4u,  // x=vertexCount, y=relVertBase, z=morphCount, w=relMorphBase
  offsets:vec4u, // x=relOutBase, y=jointCount, z=relExtraBase, w=relSkinBase
  pad:vec4u,
};
struct BaseVert{px:f32,py:f32,pz:f32,nx:f32,ny:f32,nz:f32,u:f32,v:f32,a0:f32,a1:f32,a2:f32,a3:f32};
struct SkinWeight{j01:u32,j23:u32,w0:f32,w1:f32,w2:f32,w3:f32};
struct SkinnedOut{pos:vec4f,norm:vec4f,tan:vec4f};
@group(0)@binding(0)var<uniform>u_ps:PreSkinParams;
@group(0)@binding(1)var<storage,read>srcVerts:array<BaseVert>;
@group(0)@binding(2)var<storage,read>srcExtras:array<vec4u>;
@group(0)@binding(3)var<storage,read>skinWeights:array<SkinWeight>;
@group(0)@binding(4)var<storage,read>curJoints:array<mat4x4f>;
@group(0)@binding(5)var<storage,read>morphDeltas:array<vec4f>;
@group(0)@binding(6)var<storage,read_write>outVerts:array<SkinnedOut>;
fn safeNorm(v:vec3f,fb:vec3f)->vec3f{let d=dot(v,v);return select(fb,v*inverseSqrt(d),d>1e-30);}
fn evalSkinMat(sw:SkinWeight)->mat4x4f{
  let j0=sw.j01&65535u;let j1=sw.j01>>16u;let j2=sw.j23&65535u;let j3=sw.j23>>16u;
  let ws=sw.w0+sw.w1+sw.w2+sw.w3;
  if(ws<=1e-5){return mat4x4f(vec4f(1.0,0.0,0.0,0.0),vec4f(0.0,1.0,0.0,0.0),vec4f(0.0,0.0,1.0,0.0),vec4f(0.0,0.0,0.0,1.0));}
  let iw=1.0/ws;let mj=max(u_ps.offsets.y,1u)-1u;
  return curJoints[min(j0,mj)]*(sw.w0*iw)+curJoints[min(j1,mj)]*(sw.w1*iw)+curJoints[min(j2,mj)]*(sw.w2*iw)+curJoints[min(j3,mj)]*(sw.w3*iw);
}
@compute @workgroup_size(64,1,1)
fn cs_pre_skin(@builtin(global_invocation_id)gid:vec3u){
  let lv=gid.x;if(lv>=u_ps.counts.x){return;}
  let bv=srcVerts[u_ps.counts.y+lv];
  var lp=vec3f(bv.px,bv.py,bv.pz);var ln=vec3f(bv.nx,bv.ny,bv.nz);
  let rt=unpack4x8snorm(srcExtras[u_ps.offsets.z+lv].w);
  let mc=min(u_ps.counts.z,8u);
  if(mc>0u){
    let vs=u_ps.counts.x;let mb=u_ps.counts.w;
    for(var k=0u;k<8u;k++){
      if(k>=mc){break;}
      let w=select(u_ps.morphWeights1[k-4u],u_ps.morphWeights0[k],k<4u);
      let t=select(u_ps.morphIndices1[k-4u],u_ps.morphIndices0[k],k<4u);
      if(abs(w)>1e-5){let ix=mb+(t*vs+lv)*2u;lp+=morphDeltas[ix].xyz*w;ln+=morphDeltas[ix+1u].xyz*w;}
    }
    ln=safeNorm(ln,vec3f(bv.nx,bv.ny,bv.nz));
  }
  let sw=skinWeights[u_ps.offsets.w+lv];
  let sm=evalSkinMat(sw);
  let cp=(sm*vec4f(lp,1.0)).xyz;
  let c0=cross(sm[1].xyz,sm[2].xyz);let c1=cross(sm[2].xyz,sm[0].xyz);let c2=cross(sm[0].xyz,sm[1].xyz);
  let detSign=select(1.0,-1.0,dot(sm[0].xyz,c0)<0.0);
  let cn=safeNorm((c0*ln.x+c1*ln.y+c2*ln.z)*detSign,ln);
  let tv0=(sm*vec4f(rt.xyz,0.0)).xyz;
  let tv1=tv0-cn*dot(tv0,cn);
  let hasTan=dot(rt.xyz,rt.xyz)>1e-4&&dot(tv1,tv1)>1e-8;
  let ct=select(vec4f(0.0),vec4f(tv1*inverseSqrt(max(dot(tv1,tv1),1e-12)),select(1.0,-1.0,rt.w<0.0)*detSign),hasTan);
  outVerts[u_ps.offsets.x+lv]=SkinnedOut(vec4f(cp,1.0),vec4f(cn,0.0),ct);
}`;

// Raster motion vector pass writing unjittered screen-space UV velocity into rg16float via fragment RENDER_ATTACHMENT.
// Handles rigid object motion (prevInstances), dynamic updateMeshVertices (prevPosBuf), wind-swayed foliage, AND pre-skinned/morphed/post-skin meshes!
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

// Pre-skinned vertex buffer layout: slot 0 = deformed 48 B/vert {pos, norm, tan}, slot 1 = base uv/attr, slot 2 = extra vCol/uv1.
export const VB_PRESKIN = /* @__PURE__ */ Object.freeze([
  Object.freeze({
    arrayStride: 48, stepMode: 'vertex',
    attributes: [
      { shaderLocation: 0, offset: 0, format: 'float32x3' },  // SkinnedOut.pos.xyz
      { shaderLocation: 1, offset: 16, format: 'float32x3' }, // SkinnedOut.norm.xyz
      { shaderLocation: 6, offset: 32, format: 'float32x4' }, // SkinnedOut.tan (deformed Gram-Schmidt tangent!)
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
    ],
  }),
]);

export const VB_PRESKIN_SCALAR = /* @__PURE__ */ Object.freeze([
  Object.freeze({
    arrayStride: 48, stepMode: 'vertex',
    attributes: [
      { shaderLocation: 0, offset: 0, format: 'float32x3' },  // SkinnedOut.pos.xyz
      { shaderLocation: 1, offset: 16, format: 'float32x3' }, // SkinnedOut.norm.xyz
      { shaderLocation: 6, offset: 32, format: 'float32x4' }, // SkinnedOut.tan (deformed Gram-Schmidt tangent!)
      { shaderLocation: 7, offset: 28, format: 'float32' },   // SkinnedOut.norm.w -> G4FieldInput.vertexScalar!
    ],
  }),
  VB_PRESKIN[1],
  VB_PRESKIN[2],
]);

export const VB_PRESKIN_MASK = /* @__PURE__ */ Object.freeze({
  arrayStride: 4, stepMode: 'vertex',
  attributes: [{ shaderLocation: 8, offset: 0, format: 'unorm8x4' }],
});

/** Patch a `defineMaterial` mesh vertex shader reading `vertexScalar` so pre-skinned draws stream `outCur.norm.w` (offset 28) at `@location(7)`. */
export function patchPreSkinVertexScalarWgsl(code) {
  if (!code || !code.includes('let g4_vs=0.0;')) return null;
  return code
    .replace('@location(6)tangent:vec4f', '@location(6)tangent:vec4f,@location(7)vScalar:f32')
    .replace('let g4_vs=0.0;', 'let g4_vs=v.vScalar;');
}

const VB_PRESKIN_MOTION = /* @__PURE__ */ Object.freeze([
  ...VB_PRESKIN,
  Object.freeze({
    arrayStride: 48, stepMode: 'vertex',
    attributes: [{ shaderLocation: 7, offset: 0, format: 'float32x3' }], // outPrev.pos.xyz
  }),
]);

const SKIN_TO_BASE_PIPE = {
  pSO: 'pO', pSOCW: 'pOCW', pSC: 'pC', pSD: 'pD', pSCCW: 'pCCW', pSDCW: 'pDCW',
  pSTr: 'pTr', pSTrCW: 'pTrCW', pSTrDS: 'pTrDS', pSTrDSCW: 'pTrDSCW',
  wboitS: 'wboit', wboitSCW: 'wboitCW',
  shSO: 'shO', shSOCW: 'shOCW', shSC: 'shC', shSD: 'shD',
  shSOClip: 'shOClip', shSOCWClip: 'shOCWClip', shSCClip: 'shCClip', shSDClip: 'shDClip',
  pkS: 'pk', pkSCW: 'pkCW', pkSC: 'pkC',
  gSB: 'gB', gSBCW: 'gBCW', gSF: 'gF', gSFCW: 'gFCW',
};

function countActiveMorphs(r) {
  const w = r.allMorphWeights ?? r.obj?.morphWeights ?? r.mesh?.source?.morphWeights;
  if (!w?.length) return 0;
  let n = 0;
  for (let i = 0; i < w.length; i++) if (Math.abs(w[i]) > 1e-6) n++;
  return n;
}

/**
 * Manages once-per-frame GPU compute pre-skinning with dual ping-pong 48 B/vert `{ pos, norm, tan }` buffers,
 * stable `RangeAllocator` slots (immune to hide/add/remove shifts), lazy CSR/uncapped-morph runner,
 * 128 MiB slab binding caps, and full `defineMaterial` + custom render-state (`stencil`/`blending`/`ssss`) draw support.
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
    this.allocator = new RangeAllocator(0);
    this.slots = new Map();     // parentRecord -> { offset, count, meshId, pendingInit, initialized }
    this.slotsById = new Map(); // id -> parentRecord
    this.bufA = null;
    this.bufB = null;
    this.phase = 0;
    this.hasFrame = false;
    this.outCapacity = 0;
    this.generation = 0;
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
    this._csr = null;
    this._csrLoading = null;
    this._pendingInitSlots = [];
    this._retired = [];
    this._slotVer = 1;
    const self = this;
    this.outDesc = Object.freeze({
      layout: PRE_SKIN_LAYOUT,
      get generation() { return self.generation; },
      slotOf: (id) => self.getSlot(id),
    });
  }

  get outCur() { return this.phase ? this.bufB : this.bufA; }
  get outPrev() { return this.phase ? this.bufA : this.bufB; }
  get outBuf() { return this.outCur; }
  get prevBuf() { return this.outPrev; }

  /** Ensure lazily loaded CSR + >8-morph compute runner is ready. */
  ensureCsr() {
    if (this._csr) return Promise.resolve(this._csr);
    const d = this.device;
    this._csrLoading ??= import('./pre-skin-csr.mjs').then((mod) => {
      if (this.device !== d || !this.paramsBuf) return null;
      this._csr = new mod.PreSkinCsrRunner(d);
      return this._csr;
    }, (e) => { this._csrLoading = null; throw e; });
    return this._csrLoading;
  }

  /** Lookup stable pre-skin slot metadata for a skinned object id or record (exposed on `PassContext.getPreSkinSlot` / `preSkinOut.slotOf`). */
  getSlot(idOrRec) {
    const rec = typeof idOrRec === 'string' || typeof idOrRec === 'number'
      ? this.slotsById.get(String(idOrRec))
      : (idOrRec?.parent ?? idOrRec);
    const s = rec ? this.slots.get(rec) : null;
    if (!s || !this.outCur) return null;
    return {
      offset: s.offset,
      count: s.count,
      vertexCount: s.count,
      byteOffset: s.offset * 48,
      byteSize: s.count * 48,
      stride: 48,
      version: s.version,
      generation: this.generation,
      historyValid: s.historyValid,
      dispatched: Boolean(s.dispatched),
      buffer: this.outCur,
      prevBuffer: this.outPrev,
    };
  }

  _retire(buf) {
    if (!buf) return;
    this._retired.push(buf);
    queueMicrotask(() => {
      const drop = () => {
        const i = this._retired.indexOf(buf);
        if (i >= 0) this._retired.splice(i, 1);
        try { buf.destroy(); } catch { /* gone */ }
      };
      const done = this.device?.queue?.onSubmittedWorkDone?.();
      if (done && typeof done.then === 'function') done.then(drop, drop);
      else drop();
    });
  }

  _growPingPong(enc, minVerts) {
    const need = Math.max(64, minVerts);
    if (this.bufA && this.bufB && this.outCapacity >= need) return;
    const maxBuf = this.device.limits?.maxBufferSize ?? 268435456;
    const maxV = Math.floor(maxBuf / 48);
    if (need > maxV) {
      throw new RangeError(`[Gelatin] GPU buffer pool "pre-skin-out" requested ${need * 48} bytes, exceeding device.limits.maxBufferSize (${maxBuf} bytes).`);
    }
    let nextCap = Math.max(need, this.outCapacity ? this.outCapacity * 2 : 64);
    if (nextCap > maxV) nextCap = maxV;
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const bytes = nextCap * 48;
    const newA = this.device.createBuffer({ label: 'pre-skin-out-a', size: bytes, usage });
    const newB = this.device.createBuffer({ label: 'pre-skin-out-b', size: bytes, usage });
    if (this.bufA && this.bufB) {
      const oldA = this.bufA, oldB = this.bufB;
      const copyEnc = enc ?? this.device.createCommandEncoder({ label: 'pre-skin-grow' });
      copyEnc.copyBufferToBuffer(oldA, 0, newA, 0, oldA.size);
      copyEnc.copyBufferToBuffer(oldB, 0, newB, 0, oldB.size);
      if (!enc) {
        this.device.queue.submit([copyEnc.finish()]);
        oldA.destroy();
        oldB.destroy();
      } else {
        // Defer destruction until after the caller submits `enc` (prevents Dawn "used in submit while destroyed").
        this._retire(oldA);
        this._retire(oldB);
      }
    }
    this.bufA = newA;
    this.bufB = newB;
    this.generation++;
    this.allocator.grow(nextCap);
    this.outCapacity = nextCap;
  }

  ensureOutBuffer(totalVerts, enc = null) {
    this._growPingPong(enc, totalVerts);
    return this.outCur;
  }

  _allocSlotFor(rec, enc) {
    const vc = rec.mesh.vertices;
    let s = this.slots.get(rec);
    if (s && s.count === vc && s.meshId === rec.mesh.id) return s;
    if (s) this.allocator.release(s.offset, s.count);
    let offset = this.allocator.alloc(vc);
    if (offset < 0) {
      this._growPingPong(enc, this.allocator.size + vc);
      offset = this.allocator.alloc(vc);
    }
    s = { offset, count: vc, meshId: rec.mesh.id, version: this._slotVer++, historyValid: false, dispatched: false, lastVisible: rec.visible !== false };
    if (!rec.mesh._warnedMorphTan) {
      const mts = rec.mesh.targets?.length ? rec.mesh.targets : rec.mesh.source?.morphTargets;
      if (mts?.some((t) => t?.tangents?.length > 0)) {
        rec.mesh._warnedMorphTan = true;
        warnOnce('Pre-skin compute does not yet consume MorphTarget.tangents deltas; base vertex tangents are still deformed by the skinning matrix.');
      }
    }
    this.slots.set(rec, s);
    if (rec.id != null) this.slotsById.set(String(rec.id), rec);
    return s;
  }

  _pruneRemoved(world) {
    const byId = world?.records?.byId;
    if (!byId) return;
    for (const [rec, s] of this.slots) {
      if (byId.get(rec.id) !== rec) {
        this.allocator.release(s.offset, s.count);
        this.slots.delete(rec);
        if (this.slotsById.get(String(rec.id)) === rec) this.slotsById.delete(String(rec.id));
      }
    }
  }

  /** Reset temporal history for one skinned object (`id`) or all slots (`id == null`) so teleports emit zero ghost velocity. */
  resetHistory(id = null) {
    if (id == null) {
      for (const s of this.slots.values()) s.historyValid = false;
      return true;
    }
    const rec = this.slotsById.get(String(id));
    const s = rec ? this.slots.get(rec) : null;
    if (!s) return false;
    s.historyValid = false;
    return true;
  }

  /** Build/cache a render pipeline consuming pre-skinned `outCur` (slot 0) + static UV/extra buffers (slots 1, 2) without re-skinning! */
  getDrawPipeline(pipes, pipeKey, rttFormat = null, opts = null) {
    if (!pipes) return null;
    if (pipes !== this._pipesRef) { this._pipesRef = pipes; this._drawPipes.clear(); }
    const look = opts?.look ?? null;
    let baseKey = SKIN_TO_BASE_PIPE[pipeKey] ?? null;
    if (!baseKey && pipeKey?.startsWith('skinned:') && look?.fieldGraph?.wgsl) {
      const sp = pipeKey.lastIndexOf(' ');
      const variant = sp > 0 ? pipeKey.slice(sp + 1) : 'opaque';
      const meshOwn = pipes.field(look.fieldGraph, 'mesh', look.name ?? 'preskin-field', () => {});
      if (meshOwn) baseKey = meshOwn.name(variant);
    }
    if (!baseKey || !pipes.described?.[baseKey]) return null;
    const isShadow = Boolean(opts?.isShadow), isPick = Boolean(opts?.isPick);
    const customState = !isShadow && !isPick && !rttFormat && !baseKey.startsWith('pk') && !baseKey.includes(' pk') && hasCustomRenderState(look);
    const eff = pipes._effTraits ? pipes._effTraits(baseKey, pipes.traits) : pipes.traits;
    const dsFmt = isShadow ? 'depth16unorm' : (opts?.dsFmt ?? (isPick || rttFormat ? 'depth32float' : pipes.depthFormat));
    const sc = (isShadow || isPick || rttFormat) ? 1 : (opts?.ms ?? pipes.msaa);
    const blend = customState ? resolveBlendState(look) : null;
    const st = customState && dsFmt === 'depth24plus-stencil8' ? look.stencil : null;
    const bias = customState && look.polygonOffset ? -Math.round(look.polygonOffsetUnits || 0) : 0;
    const slope = customState && look.polygonOffset ? -(look.polygonOffsetFactor || 0) : 0;
    const cw = customState && look.colorWrite === false ? 0 : (globalThis.GPUColorWrite?.ALL ?? 15);
    const dt = customState ? look.depthTest !== false : true;
    const dwOverride = customState && typeof look.depthWrite === 'boolean' ? look.depthWrite : null;
    const isWgTrans = Boolean(opts?.gbufTrans);
    const csOn = Boolean(!isShadow && !isPick && !rttFormat && pipes._contactShadowActive);
    const gb = Boolean(!isShadow && !isPick && !rttFormat && (!opts?.isTransparent || isWgTrans) && (!blend || isWgTrans) && pipes._gbufActive && pipes._isGbufKey?.(baseKey));
    const dcOn = Boolean(!isShadow && !isPick && pipes._decalsActive);
    const cacheKey = `${baseKey}:${rttFormat ?? ''}:${eff}:${dsFmt}:${sc}:${opts?.fmt ?? ''}:${+Boolean(pipes._sunVisActive)}:${+csOn}:${+gb}:${+dcOn}:${+customState}:${+dt}:${dwOverride ?? ''}:${cw}:${bias}:${slope}:${blend ? JSON.stringify(blend) : ''}:${st ? JSON.stringify(st) : ''}`;
    let p = this._drawPipes.get(cacheKey);
    if (p) return p;

    const fn = pipes.described[baseKey];
    const baseDesc = pipes._desc ? pipes._desc(fn, eff, pipes._sunVisActive, csOn, gb, dcOn) : fn();
    const rawCode = baseDesc._code ?? baseDesc.vertex?.module?.code ?? fn.code;
    const vsScalarCode = patchPreSkinVertexScalarWgsl(rawCode);
    const scalarMod = vsScalarCode ? pipes._mod(vsScalarCode) : null;
    let ep = blend && baseDesc.fragment?.entryPoint === 'fs_pbr' ? 'fs_pbr_blend' : baseDesc.fragment?.entryPoint;
    if (sc <= 1 && ep === 'fs_pbr_cutout4') {
      ep = (rawCode || '').includes('fn fs_pbr_cutout(') ? 'fs_pbr_cutout' : 'fs_pbr';
    }
    const canTrim = eff >= 0 && baseDesc.fragment && TRIM_FS_RE.test(ep);
    const stageSrc = vsScalarCode ?? rawCode ?? baseDesc.vertex?.module;
    const vertConst = /^vs_pbr/.test(baseDesc.vertex?.entryPoint) && eff >= 0
      ? filterStageConstants(stageSrc, baseDesc.vertex.entryPoint, { G4_KHR_EXT: (eff & KHR_EXT_BIT) ? 1 : 0 })
      : undefined;
    const fragConst = canTrim
      ? filterStageConstants(vsScalarCode ?? rawCode ?? baseDesc.fragment?.module, ep, traitConstants(eff))
      : baseDesc.fragment?.constants;

    let targets = baseDesc.fragment?.targets;
    if (targets) {
      if (rttFormat) targets = [{ format: rttFormat }];
      else if (customState) targets = targets.map((t, idx) => ({ ...t, ...(idx === 0 && opts?.fmt ? { format: opts.fmt } : null), ...(idx === 0 && blend ? { blend } : null), writeMask: cw === 0 ? 0 : (t.writeMask ?? cw) }));
    }
    let depthStencil = baseDesc.depthStencil;
    if (depthStencil) {
      const dw = dt && (dwOverride !== null ? dwOverride : depthStencil.depthWriteEnabled);
      const dc = dt ? (depthStencil.depthCompare ?? 'greater-equal') : 'always';
      depthStencil = {
        ...depthStencil,
        format: dsFmt,
        depthWriteEnabled: dw,
        depthCompare: dc,
        ...(bias || slope ? { depthBias: bias, depthBiasSlopeScale: slope } : null),
        ...(st ? { stencilFront: st.front, stencilBack: st.back, stencilReadMask: st.readMask, stencilWriteMask: st.writeMask } : null),
      };
    }

    const hasMasks = Boolean(rawCode?.includes('@location(8)sMask:vec4f'));
    const psBuffers = hasMasks ? [...(scalarMod ? VB_PRESKIN_SCALAR : VB_PRESKIN), VB_PRESKIN_MASK] : (scalarMod ? VB_PRESKIN_SCALAR : VB_PRESKIN);
    const desc = {
      ...baseDesc,
      label: `preskin:${baseKey}`,
      vertex: { ...baseDesc.vertex, ...(scalarMod ? { module: scalarMod } : null), buffers: psBuffers, ...(vertConst ? { constants: vertConst } : null) },
      ...(baseDesc.fragment ? { fragment: { ...baseDesc.fragment, ...(scalarMod ? { module: scalarMod } : null), entryPoint: ep, targets, ...(fragConst ? { constants: fragConst } : null) } } : null),
      ...(depthStencil ? { depthStencil } : null),
      multisample: { count: rttFormat ? 1 : sc },
    };
    p = this.device.createRenderPipeline(desc);
    pipes.tagPipeline?.(p, desc.layout, hasMasks);
    this._drawPipes.set(cacheKey, p);
    return p;
  }

  /** Draw a skinned item using pre-skinned `outCur` vertices (supports built-in, defineMaterial, stencil, blend, shadow, pick & SSSS!). */
  drawItem(pass, it, world, pipes, miBg, rttFormat = null, opts = null) {
    const outCur = this.outCur;
    if (!outCur || !it.sk) return -1;
    const rawPipe = opts?.clipSh ? clipShadowPipe(it.pipe) : it.pipe;
    const pipeNames = it.back ? [it.back, rawPipe] : [rawPipe];
    const madePipes = [];
    for (let i = 0; i < pipeNames.length; i++) {
      const mp = this.getDrawPipeline(pipes, pipeNames[i], rttFormat, opts);
      if (!mp) return -1;
      madePipes.push(mp);
    }
    const recs = it.r?.group && !it.r.group.single ? it.r.group.records : [it.r];
    const fmt = it.mesh.indexFormat ?? 'uint32';
    pass.setIndexBuffer(fmt === 'uint16' ? world.indexBuffer16 : world.indexBuffer, fmt);
    pass.setBindGroup(1, miBg);
    const getG3 = opts?.getGroup3ForLayout ?? ((layout) => {
      const bg = opts?.g3Bg ?? (opts?.useLx ? opts.lightExtBg : null);
      return bg && (!bg.layout || bg.layout === layout) ? bg : null;
    });
    pass.setVertexBuffer(1, world.vertexBuffer, it.mesh.baseVertex * 48);
    pass.setVertexBuffer(2, world.extraBuffer, it.mesh.baseVertex * 16);
    const look = opts?.look;
    const setSt = Boolean(!opts?.isShadow && !opts?.isPick && !rttFormat && look?.stencil && opts?.dsFmt === 'depth24plus-stencil8');
    let calls = 0;
    for (let pIdx = 0; pIdx < madePipes.length; pIdx++) {
      const mp = madePipes[pIdx];
      if (!bindPipelineGroups23(pass, pipes, mp, it.uniforms, opts?.emptyBg, getG3)) continue;
      if (pipes.needsSurfaceMasks?.(mp)) pass.setVertexBuffer(3, world.ensureSurfaceMasksBuffer(), it.mesh.baseVertex * 4);
      pass.setPipeline(mp);
      if (setSt) {
        pass.setStencilReference?.((look.stencil.reference ?? 0) & 0xff);
        if (!opts?.isTransparent && look.stencil.writeMask) opts.onStencilWrite?.(look.stencil.writeMask & 0xff);
      }
      for (let i = 0; i < recs.length; i++) {
        const rec = recs[i];
        if (!rec || rec.visible === false || rec.slot < 0) continue;
        const off = rec.preSkinOffset ?? rec.parent?.preSkinOffset;
        if (off == null) continue;
        pass.setVertexBuffer(0, outCur, off * 48);
        pass.drawIndexed(it.mesh.count, 1, it.mesh.firstIndex, 0, rec.slot);
        calls++;
      }
    }
    this.preSkinnedDraws += calls;
    return calls;
  }

  /** Copy brand-new, unhidden, or topology-changed pre-skin slots from `outCur` -> `outPrev` AFTER `preShadow` computes so 0 ghost velocity occurs. */
  syncNewSlots(enc) {
    if (!this._pendingInitSlots.length || !this.outCur || !this.outPrev) return;
    for (const s of this._pendingInitSlots) {
      enc.copyBufferToBuffer(this.outCur, s.offset * 48, this.outPrev, s.offset * 48, s.count * 48);
      s.historyValid = true;
    }
    this._pendingInitSlots.length = 0;
  }

  /** Snapshot current instance buffer at end of main frame so next frame has exact previous transforms. */
  snapshotHistory(enc, _jointBuf, instanceBuf) {
    if (instanceBuf && instanceBuf.size > 0) {
      if (!this.prevInstanceBuf || this.prevInstanceBytes < instanceBuf.size) {
        // MotionVectorPass may have bound the previous buffer in the same unsubmitted `enc` — retire after submit!
        if (this.prevInstanceBuf) this._retire(this.prevInstanceBuf);
        this.prevInstanceBytes = instanceBuf.size;
        this.prevInstanceBuf = this.device.createBuffer({ label: 'pre-skin-prev-inst', size: instanceBuf.size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      }
      enc.copyBufferToBuffer(instanceBuf, 0, this.prevInstanceBuf, 0, instanceBuf.size);
    }
    this.hasFrame = true;
    this.hasHistory = true;
  }

  /** Dispatch once-per-frame pre-skinning compute pass for all unique active skinned parent records in `world`. */
  dispatch(enc, world, tsWrites = null) {
    for (const s of this.slots.values()) s.dispatched = false;
    const skinned = world?.skinned;
    if (!skinned?.length || !world.joints?.buffer) { this.dispatchedVerts = 0; return 0; }
    // Flip ping-pong phase at start of a new presented frame so post-render pickAt/RTT always sees current outCur!
    if (this.hasFrame) this.phase ^= 1;
    this._pruneRemoved(world);

    // Mark hidden slots invalid so unhiding resets outPrev = outCur (0 ghost velocity!) without shifting live slots.
    for (const [rec, s] of this.slots) {
      if (rec.visible === false) { s.lastVisible = false; s.historyValid = false; }
    }
    // Pre-size ping-pong buffers once for all new skinned slots so multi-character frames grow at most once!
    let extraVerts = 0;
    for (let i = 0; i < skinned.length; i++) {
      const r = skinned[i];
      if (!r.mesh?.vertices || !r.skin || r.visible === false) continue;
      const cur = this.slots.get(r);
      if (!cur || cur.count !== r.mesh.vertices || cur.meshId !== r.mesh.id) extraVerts += r.mesh.vertices;
    }
    if (extraVerts > 0 && (!this.bufA || !this.bufB || this.allocator.used + extraVerts > this.outCapacity)) {
      this._growPingPong(enc, this.allocator.used + extraVerts);
    }
    // Ensure stable RangeAllocator slots (hiding/adding one character NEVER shifts any other character's slot!)
    let totalVerts = 0;
    const csrList = [], fastList = [];
    this._pendingInitSlots.length = 0;
    for (let i = 0; i < skinned.length; i++) {
      const r = skinned[i];
      if (!r.mesh?.vertices || !r.skin || r.visible === false) continue;
      const slot = this._allocSlotFor(r, enc);
      if (!slot.lastVisible) { slot.lastVisible = true; slot.historyValid = false; }
      r.preSkinOffset = slot.offset;
      if (r.subRecords) for (const sub of r.subRecords) sub.preSkinOffset = slot.offset;
      if (!slot.historyValid) this._pendingInitSlots.push(slot);
      totalVerts += r.mesh.vertices;
      const needCsr = Boolean(r.mesh.hasCsrSkin || r.mesh.hasCsrMorph || countActiveMorphs(r) > 8);
      if (needCsr) csrList.push({ r, slot });
      else fastList.push({ r, slot });
    }
    const outCur = this.outCur;
    if (!outCur) { this.dispatchedVerts = 0; return 0; }
    if (csrList.length && !this._csr) this.ensureCsr();

    const d = this.device;
    const maxBind = Math.min(MAX_SLAB_BYTES, d.limits?.maxStorageBufferBindingSize ?? MAX_SLAB_BYTES);
    const align = Math.max(256, d.limits?.minStorageBufferOffsetAlignment ?? 256);

    if (fastList.length > this.paramsCap) {
      this._retire(this.paramsBuf);
      this.paramsCap = Math.max(fastList.length, this.paramsCap * 2);
      this.paramsBuf = d.createBuffer({ label: 'pre-skin-params', size: this.paramsCap * 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    }

    const csrWeightMap = csrList.length && this._csr ? (this._csr.ensureParams(csrList.length), this._csr.packWeights(csrList.map((x) => x.r))) : null;
    const morphBuf = world.morphBuffer ?? world.joints.buffer;
    const pass = enc.beginComputePass({ label: 'pre-skin-compute', ...(tsWrites ?? {}) });

    // 1. Fast 4-weight / <=8-morph path (with 128 MiB 256-B aligned storage slices!)
    if (fastList.length && world.skinBuffer) {
      pass.setPipeline(this.pipeline);
      const slotAb = this._slotAb, slotF = this._slotF, slotU = this._slotU;
      for (let i = 0; i < fastList.length; i++) {
        const { r, slot } = fastList[i], e = r.mesh, vc = e.vertices;
        const vSl = sliceBuf(world.vertexBuffer.size, e.baseVertex, vc, 48, maxBind, align, 'scene-vertices');
        const xSl = sliceBuf(world.extraBuffer.size, e.baseVertex, vc, 16, maxBind, align, 'scene-extras');
        const sSl = sliceBuf(world.skinBuffer.size, e.baseVertex, vc, 24, maxBind, align, 'scene-skin-weights');
        const oSl = sliceBuf(outCur.size, slot.offset, vc, 48, maxBind, align, 'pre-skin-out');
        const mSl = e.morphRoom > 0 && world.morphBuffer
          ? sliceBuf(world.morphBuffer.size, e.morphAt, e.morphRoom, 16, maxBind, align, 'scene-morph-deltas')
          : { offset: 0, size: Math.min(maxBind, morphBuf.size), relIndex: 0 };

        if (r.morphSlot >= 0) {
          const metaOff = (r.morphSlot * 256) / 4;
          slotF.set(world.morphMeta.f32.subarray(metaOff, metaOff + 8), 0);
          slotU.set(world.morphMeta.u32.subarray(metaOff + 8, metaOff + 16), 8);
          slotU[18] = world.morphMeta.u32[metaOff + 16] ?? 0;
        } else {
          slotU.fill(0, 0, 16);
          slotU[18] = 0;
        }
        slotU[16] = vc; slotU[17] = vSl.relIndex; slotU[19] = mSl.relIndex;
        slotU[20] = oSl.relIndex; slotU[21] = r.skin.joints; slotU[22] = xSl.relIndex; slotU[23] = sSl.relIndex;
        slotU[24] = slotU[25] = slotU[26] = slotU[27] = 0;
        d.queue.writeBuffer(this.paramsBuf, i * 256, slotAb);
        const jOff = r.skin.at * 256, jSize = Math.min(maxBind, Math.max(64, r.skin.joints * 64));
        const bg = d.createBindGroup({
          layout: this.bgl,
          entries: [
            { binding: 0, resource: { buffer: this.paramsBuf, offset: i * 256, size: PRE_SKIN_UNIFORM_BYTES } },
            { binding: 1, resource: { buffer: world.vertexBuffer, offset: vSl.offset, size: vSl.size } },
            { binding: 2, resource: { buffer: world.extraBuffer, offset: xSl.offset, size: xSl.size } },
            { binding: 3, resource: { buffer: world.skinBuffer, offset: sSl.offset, size: sSl.size } },
            { binding: 4, resource: { buffer: world.joints.buffer, offset: jOff, size: jSize } },
            { binding: 5, resource: { buffer: morphBuf, offset: mSl.offset, size: mSl.size } },
            { binding: 6, resource: { buffer: outCur, offset: oSl.offset, size: oSl.size } },
          ],
        });
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(vc / 64), 1, 1);
        slot.dispatched = true;
      }
    }

    // 2. CSR variable-weight (4/8/12+) & uncapped >8 sparse/dense morph path
    if (csrList.length && this._csr) {
      for (let i = 0; i < csrList.length; i++) {
        const { r, slot } = csrList[i];
        this._csr.dispatchOne(pass, world, r, slot.offset, outCur, i, csrWeightMap.get(r));
        slot.dispatched = true;
      }
    }

    pass.end();
    this.dispatchedVerts = totalVerts;
    this.dispatchCount++;
    return fastList.length + (this._csr ? csrList.length : 0);
  }

  destroy() {
    for (const b of [this.bufA, this.bufB, this.prevInstanceBuf, this.paramsBuf, ...this._retired]) {
      try { b?.destroy(); } catch { /* gone with device */ }
    }
    this._retired.length = 0;
    this._csr?.destroy?.();
    this._drawPipes.clear();
    this.slots.clear();
    this.slotsById.clear();
    this._pendingInitSlots.length = 0;
    this.bufA = this.bufB = this.prevInstanceBuf = this.paramsBuf = this._csr = null;
    this.hasFrame = this.hasHistory = false;
  }
}

/**
 * Fragment RENDER_ATTACHMENT pass emitting unjittered rg16float raster motion vectors for rigid,
 * dynamically streamed (`prevPosBuf`), wind-swayed, and pre-skinned/morphed/post-skin-mutated objects
 * (strictly WebGPU 1.0 legal — zero STORAGE_BINDING on rg16float!).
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
    this.pipeline = this._getPipeline('rigid', depthFormat);
    this.uniBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.uniF = new Float32Array(4);
    this.prevTime = 0;
  }

  _getPipeline(mode, depthFormat) {
    const m = mode === true ? 'dynamic' : mode === false ? 'rigid' : mode;
    const key = `${m}:${depthFormat}`;
    let p = this._pipes.get(key);
    if (!p) {
      const buffers = m === 'preskin'
        ? VB_PRESKIN_MOTION
        : m === 'dynamic'
          ? [...this._vbLayouts, { arrayStride: 12, stepMode: 'vertex', attributes: [{ shaderLocation: 7, offset: 0, format: 'float32x3' }] }]
          : this._vbLayouts;
      p = this.device.createRenderPipeline({
        label: `motion-vec-${m}`,
        layout: this._pl,
        vertex: { module: this._mod, entryPoint: m === 'rigid' ? 'vs_motion_rigid' : 'vs_motion_dynamic', buffers },
        fragment: { module: this._mod, entryPoint: 'fs_motion_vec', targets: [{ format: 'rg16float' }] },
        primitive: { topology: 'triangle-list', cullMode: 'none', frontFace: 'ccw' },
        depthStencil: { format: depthFormat, depthWriteEnabled: false, depthCompare: 'greater-equal' },
      });
      this._pipes.set(key, p);
    }
    return p;
  }

  encode(enc, { motionView, depthView, depthFormat = this.depthFormat, frameMatBg, world, prevInstanceBuf, preSkin = null, time, jitterX = 0, jitterY = 0, width = 0, height = 0, drsW = 0, drsH = 0 }) {
    if (!motionView || !depthView || !world?.lists?.main?.length) return 0;
    // Sync static prevPosBuf meshes that stopped streaming so they emit exact 0 velocity on subsequent frames (`#716`).
    for (const it of world.lists.main) {
      const m = it.mesh;
      if (m?.prevPosBuf && !m._prevPosDirty && m._prevPosNeedsSync && m.source?.positions) {
        const s32 = m.source.positions instanceof Float32Array ? m.source.positions : Float32Array.from(m.source.positions);
        this.device.queue.writeBuffer(m.prevPosBuf, 0, s32, 0, Math.min(s32.length, m.vertices * 3));
        m._prevPosNeedsSync = false;
      }
    }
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
      label: 'motion-vectors',
      colorAttachments: [{ view: motionView, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }],
      depthStencilAttachment: { view: depthView, depthLoadOp: 'load', depthStoreOp: 'store', ...(stFmt ? { stencilReadOnly: true } : null) },
    });
    if (drsW > 0 && drsH > 0 && ((width > 0 && drsW < width) || (height > 0 && drsH < height))) {
      p.setViewport?.(0, 0, drsW, drsH, 0, 1);
      p.setScissorRect?.(0, 0, drsW, drsH);
    }
    const rigidPipe = this._getPipeline('rigid', depthFormat);
    let curPipe = rigidPipe, curFmt = null, customVb = false;
    p.setPipeline(rigidPipe);
    p.setBindGroup(0, frameMatBg);
    p.setBindGroup(1, bg1);
    p.setVertexBuffer(0, world.vertexBuffer);
    p.setVertexBuffer(1, world.extraBuffer);
    let calls = 0;
    for (const it of world.lists.main) {
      if (!it.n || it.pipe === 'pLine' || it.pipe === 'pLineStrip' || it.pipe === 'pPoint' || it.pipe === 'pSprite') continue;
      if (it.n === 1 && it.r?.visible === false) continue;
      const fmt = it.mesh.indexFormat ?? 'uint32';
      if (fmt !== curFmt) { curFmt = fmt; p.setIndexBuffer(fmt === 'uint16' ? world.indexBuffer16 : world.indexBuffer, fmt); }

      if (it.sk) {
        if (!preSkin?.outCur || !preSkin?.outPrev) continue;
        const psPipe = this._getPipeline('preskin', depthFormat);
        if (curPipe !== psPipe) { curPipe = psPipe; p.setPipeline(psPipe); }
        p.setVertexBuffer(1, world.vertexBuffer, it.mesh.baseVertex * 48);
        p.setVertexBuffer(2, world.extraBuffer, it.mesh.baseVertex * 16);
        customVb = true;
        const recs = it.r?.group && !it.r.group.single ? it.r.group.records : [it.r];
        for (let i = 0; i < recs.length; i++) {
          const rec = recs[i];
          if (!rec || rec.visible === false || rec.slot < 0) continue;
          const off = rec.preSkinOffset ?? rec.parent?.preSkinOffset;
          if (off == null) continue;
          p.setVertexBuffer(0, preSkin.outCur, off * 48);
          p.setVertexBuffer(3, preSkin.outPrev, off * 48);
          p.drawIndexed(it.mesh.count, 1, it.mesh.firstIndex, 0, rec.slot);
          calls++;
        }
      } else if (it.mesh.prevPosBuf) {
        const dp = this._getPipeline('dynamic', depthFormat);
        if (curPipe !== dp) { curPipe = dp; p.setPipeline(dp); }
        p.setVertexBuffer(0, world.vertexBuffer, it.mesh.baseVertex * 48);
        p.setVertexBuffer(1, world.extraBuffer, it.mesh.baseVertex * 16);
        p.setVertexBuffer(2, it.mesh.prevPosBuf);
        customVb = true;
        p.drawIndexed(it.mesh.count, it.n, it.mesh.firstIndex, 0, it.first);
        if (it.mesh._prevPosDirty) it.mesh._prevPosDirty = false;
        calls++;
      } else {
        if (curPipe !== rigidPipe) { curPipe = rigidPipe; p.setPipeline(rigidPipe); }
        if (customVb) { p.setVertexBuffer(0, world.vertexBuffer); p.setVertexBuffer(1, world.extraBuffer); customVb = false; }
        p.drawIndexed(it.mesh.count, it.n, it.mesh.firstIndex, it.mesh.baseVertex, it.first);
        calls++;
      }
    }
    p.end();
    return calls;
  }

  destroy() { try { this.uniBuf?.destroy(); } catch { /* gone with device */ } this.uniBuf = null; }
}
