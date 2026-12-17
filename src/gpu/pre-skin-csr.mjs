// @gelatin/engine/gpu/pre-skin-csr — Lazy CSR Variable-Weight (4/8/12+) & Uncapped Sparse/Dense (>8) Morph Pre-Skinning
// Zero bytes in eager @gelatin/engine/gpu boot bundle; strictly WebGPU 1.0 legal (1 uniform + 7 storage buffers <= 8,
// every storage binding sliced to <= 128 MiB maxStorageBufferBindingSize with 256-byte offset alignment).

export const MAX_SLAB_BYTES = 134217728; // 128 MiB WebGPU 1.0 baseline maxStorageBufferBindingSize
export const CSR_UNIFORM_BYTES = 64;     // 4 x vec4u

function gcd(a, b) {
  let x = Math.abs(a | 0), y = Math.abs(b | 0);
  while (y) { const t = x % y; x = y; y = t; }
  return x || 1;
}
const lcm = (a, b) => (a / gcd(a, b)) * b;

const isPow2 = (n) => Number.isSafeInteger(n) && n > 0 && (n & (n - 1)) === 0;

/**
 * Compute a WebGPU 1.0 legal storage binding slice `{ offset, size, relIndex }` strictly `<= maxBindBytes`
 * aligned to `lcm(alignBytes, strideBytes)` so element indexing stays exact integers!
 * Throws a concrete RangeError on invalid inputs, buffer overflow, or exceeding `maxBindBytes`.
 */
export function computeAlignedSlice(bufSize, rawElemStart, elemCount, strideBytes, maxBindBytes = MAX_SLAB_BYTES, alignBytes = 256, label = 'storage-pool') {
  if (!Number.isSafeInteger(bufSize) || bufSize < 0) throw new RangeError(`[Gelatin] computeAlignedSlice "${label}" bufSize (${bufSize}) must be a non-negative integer.`);
  if (!Number.isSafeInteger(rawElemStart) || rawElemStart < 0) throw new RangeError(`[Gelatin] computeAlignedSlice "${label}" start (${rawElemStart}) must be a non-negative integer.`);
  if (!Number.isSafeInteger(elemCount) || elemCount < 0) throw new RangeError(`[Gelatin] computeAlignedSlice "${label}" count (${elemCount}) must be a non-negative integer.`);
  if (!Number.isSafeInteger(strideBytes) || strideBytes <= 0) throw new RangeError(`[Gelatin] computeAlignedSlice "${label}" stride (${strideBytes}) must be a positive integer.`);
  if (!Number.isSafeInteger(maxBindBytes) || maxBindBytes < 4) throw new RangeError(`[Gelatin] computeAlignedSlice "${label}" maxBindBytes (${maxBindBytes}) must be an integer >= 4.`);
  if (!isPow2(alignBytes) || alignBytes < 4) throw new RangeError(`[Gelatin] computeAlignedSlice "${label}" alignBytes (${alignBytes}) must be a power of two >= 4.`);
  const maxBind = Math.min(MAX_SLAB_BYTES, maxBindBytes);
  const align = Math.max(256, alignBytes);
  const step = lcm(align, strideBytes);
  const rawByteStart = rawElemStart * strideBytes;
  const rawByteEnd = (rawElemStart + Math.max(1, elemCount)) * strideBytes;
  if (rawByteEnd > bufSize) {
    throw new RangeError(`[Gelatin] GPU storage slice for "${label}" [${rawByteStart}..${rawByteEnd}] exceeds buffer size (${bufSize} bytes).`);
  }
  const offset = Math.floor(rawByteStart / step) * step;
  const needBytes = Math.ceil((rawByteEnd - offset) / 4) * 4;
  if (needBytes > maxBind) {
    throw new RangeError(`[Gelatin] GPU storage slice for "${label}" requires ${needBytes} bytes, exceeding 128 MiB binding limit (${maxBind} bytes).`);
  }
  if (offset + needBytes > bufSize) {
    throw new RangeError(`[Gelatin] GPU storage slice for "${label}" [${offset}..${offset + needBytes}] exceeds buffer size (${bufSize} bytes).`);
  }
  const size = Math.min(bufSize - offset, Math.max(16, needBytes));
  return { offset, size, relIndex: rawElemStart - (offset / strideBytes) };
}

/** Validate buffer allocation against `device.limits.maxBufferSize` before calling `createBuffer()`. */
export function assertBufferLimit(device, bytes, label = 'gpu-pool') {
  const maxBuf = device?.limits?.maxBufferSize ?? 268435456;
  if (bytes > maxBuf) {
    throw new RangeError(`[Gelatin] GPU buffer pool "${label}" requested ${bytes} bytes, exceeding device.limits.maxBufferSize (${maxBuf} bytes).`);
  }
}

// Baseline WebGPU 1.0 + Naga 31.0.1 CSR compute shader (1 uniform + 7 storage buffers = 7 <= 8).
// Handles BOTH variable-weight CSR skinning (4/8/12+ influences/vert) AND uncapped sparse/dense morph targets (>8 active channels),
// plus Gram-Schmidt deformed tangent output in 48 B/vert SkinnedOut { pos, norm, tan }.
export const PRE_SKIN_CSR_WGSL = `struct CsrParams{
  counts:vec4u,    // x=vertexCount, y=relVertBase, z=relExtraBase, w=relOutBase
  skinInfo:vec4u,  // x=hasCsrSkin(0=4wt,1=CSR), y=relSkinBase(4wt), z=skinDataWordOff(CSR), w=jointCount
  morphInfo:vec4u, // x=morphMode(0=none,1=dense,2=CSR), y=morphTargetCount, z=relMorphVec4Base(dense)/morphDataWordOff(CSR), w=weightBase
  extra:vec4u,     // x=weightCount, y=0, z=0, w=0
};
struct BaseVert{px:f32,py:f32,pz:f32,nx:f32,ny:f32,nz:f32,u:f32,v:f32,a0:f32,a1:f32,a2:f32,a3:f32};
struct SkinnedOut{pos:vec4f,norm:vec4f,tan:vec4f};
@group(0)@binding(0)var<uniform>u_csr:CsrParams;
@group(0)@binding(1)var<storage,read>srcVerts:array<BaseVert>;
@group(0)@binding(2)var<storage,read>srcExtras:array<vec4u>;
@group(0)@binding(3)var<storage,read>skinBuf:array<u32>;
@group(0)@binding(4)var<storage,read>curJoints:array<mat4x4f>;
@group(0)@binding(5)var<storage,read>morphWeights:array<f32>;
@group(0)@binding(6)var<storage,read>morphBuf:array<u32>;
@group(0)@binding(7)var<storage,read_write>outVerts:array<SkinnedOut>;
fn safeNorm(v:vec3f,fb:vec3f)->vec3f{let d=dot(v,v);return select(fb,v*inverseSqrt(d),d>1e-30);}
@compute @workgroup_size(64,1,1)
fn cs_pre_skin_csr(@builtin(global_invocation_id)gid:vec3u){
  let lv=gid.x;
  let vc=u_csr.counts.x;
  if(lv>=vc){return;}
  let bv=srcVerts[u_csr.counts.y+lv];
  var lp=vec3f(bv.px,bv.py,bv.pz);
  var ln=vec3f(bv.nx,bv.ny,bv.nz);
  let rt=unpack4x8snorm(srcExtras[u_csr.counts.z+lv].w);
  let mMode=u_csr.morphInfo.x;
  let wBase=u_csr.morphInfo.w;
  let wCnt=u_csr.extra.x;
  if(mMode==1u&&wCnt>0u){
    let tCnt=min(u_csr.morphInfo.y,wCnt);
    let mBase=u_csr.morphInfo.z;
    for(var t=0u;t<tCnt;t=t+1u){
      let w=morphWeights[wBase+t];
      if(abs(w)>1e-6){
        let ix=(mBase+(t*vc+lv)*2u)*4u;
        lp+=vec3f(bitcast<f32>(morphBuf[ix]),bitcast<f32>(morphBuf[ix+1u]),bitcast<f32>(morphBuf[ix+2u]))*w;
        ln+=vec3f(bitcast<f32>(morphBuf[ix+4u]),bitcast<f32>(morphBuf[ix+5u]),bitcast<f32>(morphBuf[ix+6u]))*w;
      }
    }
    ln=safeNorm(ln,vec3f(bv.nx,bv.ny,bv.nz));
  }else if(mMode==2u&&wCnt>0u){
    let mStart=morphBuf[lv];
    let mEnd=morphBuf[lv+1u];
    let mData=u_csr.morphInfo.z;
    for(var k=mStart;k<mEnd;k=k+1u){
      let p=mData+k*8u;
      let tid=morphBuf[p];
      if(tid<wCnt){
        let w=morphWeights[wBase+tid];
        if(abs(w)>1e-6){
          lp+=vec3f(bitcast<f32>(morphBuf[p+1u]),bitcast<f32>(morphBuf[p+2u]),bitcast<f32>(morphBuf[p+3u]))*w;
          ln+=vec3f(bitcast<f32>(morphBuf[p+4u]),bitcast<f32>(morphBuf[p+5u]),bitcast<f32>(morphBuf[p+6u]))*w;
        }
      }
    }
    ln=safeNorm(ln,vec3f(bv.nx,bv.ny,bv.nz));
  }
  var sm=mat4x4f(vec4f(0.0),vec4f(0.0),vec4f(0.0),vec4f(0.0));
  var ws=0.0;
  let mj=max(u_csr.skinInfo.w,1u)-1u;
  if(u_csr.skinInfo.x!=0u){
    let sStart=skinBuf[lv];
    let sEnd=skinBuf[lv+1u];
    let sData=u_csr.skinInfo.z;
    for(var k=sStart;k<sEnd;k=k+1u){
      let p=sData+k*2u;
      let j=min(skinBuf[p],mj);
      let w=bitcast<f32>(skinBuf[p+1u]);
      if(w>0.0){sm=sm+curJoints[j]*w;ws=ws+w;}
    }
  }else{
    let sb=(u_csr.skinInfo.y+lv)*6u;
    let j01=skinBuf[sb];let j23=skinBuf[sb+1u];
    let w0=bitcast<f32>(skinBuf[sb+2u]);let w1=bitcast<f32>(skinBuf[sb+3u]);
    let w2=bitcast<f32>(skinBuf[sb+4u]);let w3=bitcast<f32>(skinBuf[sb+5u]);
    ws=w0+w1+w2+w3;
    if(ws>1e-5){
      sm=curJoints[min(j01&65535u,mj)]*w0+curJoints[min(j01>>16u,mj)]*w1+curJoints[min(j23&65535u,mj)]*w2+curJoints[min(j23>>16u,mj)]*w3;
    }
  }
  if(ws>1e-5){
    let iw=1.0/ws;
    sm=mat4x4f(sm[0]*iw,sm[1]*iw,sm[2]*iw,sm[3]*iw);
  }else{
    sm=mat4x4f(vec4f(1.0,0.0,0.0,0.0),vec4f(0.0,1.0,0.0,0.0),vec4f(0.0,0.0,1.0,0.0),vec4f(0.0,0.0,0.0,1.0));
  }
  let cp=(sm*vec4f(lp,1.0)).xyz;
  let c0=cross(sm[1].xyz,sm[2].xyz);let c1=cross(sm[2].xyz,sm[0].xyz);let c2=cross(sm[0].xyz,sm[1].xyz);
  let detSign=select(1.0,-1.0,dot(sm[0].xyz,c0)<0.0);
  let cn=safeNorm((c0*ln.x+c1*ln.y+c2*ln.z)*detSign,ln);
  let tv0=(sm*vec4f(rt.xyz,0.0)).xyz;
  let tv1=tv0-cn*dot(tv0,cn);
  let hasTan=dot(rt.xyz,rt.xyz)>1e-4&&dot(tv1,tv1)>1e-8;
  let ct=select(vec4f(0.0),vec4f(tv1*inverseSqrt(max(dot(tv1,tv1),1e-12)),select(1.0,-1.0,rt.w<0.0)*detSign),hasTan);
  outVerts[u_csr.counts.w+lv]=SkinnedOut(vec4f(cp,1.0),vec4f(cn,0.0),ct);
}`;

/** Validate CSR `skinOffsets` monotonicity/bounds, array length match, and `skinJointIds` strictly against `jointCount` (throws `RangeError`, never silently clamps!). */
export function validateCsrJointIds(meshEntry, jointCount = 0) {
  const src = meshEntry?.source, jc = jointCount | 0;
  if (!src?.skinOffsets || !src.skinJointIds || !src.skinJointWeights) return;
  const offs = src.skinOffsets, jids = src.skinJointIds, wts = src.skinJointWeights;
  const vc = meshEntry.vertices ?? Math.floor((src.positions?.length ?? 0) / 3);
  const id = meshEntry.id ?? '?';
  if (offs.length < vc + 1) {
    throw new RangeError(`[Gelatin] CSR skinOffsets length (${offs.length}) < vertexCount + 1 (${vc + 1}) for mesh ${id}.`);
  }
  if (wts.length !== jids.length) {
    throw new RangeError(`[Gelatin] CSR skinJointWeights length (${wts.length}) !== skinJointIds length (${jids.length}) for mesh ${id}.`);
  }
  let prev = 0;
  for (let v = 0; v <= vc; v++) {
    const o = offs[v];
    if (!Number.isInteger(o) || o < 0) {
      throw new RangeError(`[Gelatin] CSR skinOffsets[${v}] = ${o} must be a non-negative integer for mesh ${id}.`);
    }
    if (v > 0 && o < prev) {
      throw new RangeError(`[Gelatin] CSR skinOffsets[${v}] (${o}) < skinOffsets[${v - 1}] (${prev}); offsets must be monotonically non-decreasing for mesh ${id}.`);
    }
    if (o > jids.length) {
      throw new RangeError(`[Gelatin] CSR skinOffsets[${v}] (${o}) exceeds skinJointIds length (${jids.length}) for mesh ${id}.`);
    }
    prev = o;
  }
  if (jc <= 0) return;
  for (let i = offs[0]; i < prev; i++) {
    if (!(wts[i] > 0)) continue;
    const j = jids[i];
    if (!Number.isInteger(j) || j < 0 || j >= jc) {
      throw new RangeError(`[Gelatin] CSR skinJointIds[${i}] = ${j} is out of range [0, ${jc - 1}] for mesh ${id} (jointCount=${jc}).`);
    }
  }
}

/** Pack CSR variable-weight skin data into ONE GPU buffer: `[offsets[0..vc], (jointId, weightBits) * N]`. */
export function ensureCsrSkinBuffer(device, meshEntry, jointCount = 0) {
  validateCsrJointIds(meshEntry, jointCount);
  if (meshEntry._csrSkinBuf && meshEntry._csrSkinDev === device) {
    return { buffer: meshEntry._csrSkinBuf, dataWordOff: meshEntry._csrSkinDataWordOff };
  }
  const src = meshEntry.source, vc = meshEntry.vertices;
  const offs = src.skinOffsets, jids = src.skinJointIds, wts = src.skinJointWeights;
  const infCount = offs ? Math.min(offs[vc] ?? 0, jids?.length ?? 0, wts?.length ?? 0) : 0;
  const dataWordOff = (vc + 1 + 3) & ~3;
  const totalWords = Math.max(4, dataWordOff + infCount * 2);
  const bytes = totalWords * 4;
  assertBufferLimit(device, bytes, 'pre-skin-csr-weights');
  if (bytes > Math.min(MAX_SLAB_BYTES, device.limits?.maxStorageBufferBindingSize ?? MAX_SLAB_BYTES)) {
    throw new RangeError(`[Gelatin] CSR skin buffer for mesh ${meshEntry.id} (${bytes} bytes) exceeds 128 MiB storage binding limit.`);
  }
  const ab = new ArrayBuffer(bytes);
  const u32 = new Uint32Array(ab);
  const f32 = new Float32Array(ab);
  for (let v = 0; v <= vc; v++) u32[v] = offs[v] ?? infCount;
  for (let i = 0; i < infCount; i++) {
    const p = dataWordOff + i * 2;
    u32[p] = jids[i] >>> 0;
    f32[p + 1] = wts[i] ?? 0;
  }
  meshEntry._csrSkinBuf?.destroy?.();
  const buf = device.createBuffer({ label: 'pre-skin-csr-weights', size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(buf, 0, u32);
  meshEntry._csrSkinBuf = buf;
  meshEntry._csrSkinDev = device;
  meshEntry._csrSkinDataWordOff = dataWordOff;
  return { buffer: buf, dataWordOff };
}

/** Pack sparse CSR morph deltas into ONE GPU buffer: `[offsets[0..vc], (targetId, px, py, pz, nx, ny, nz, 0) * N]`. */
export function ensureCsrMorphBuffer(device, meshEntry) {
  if (meshEntry._csrMorphBuf && meshEntry._csrMorphDev === device) {
    return { buffer: meshEntry._csrMorphBuf, dataWordOff: meshEntry._csrMorphDataWordOff };
  }
  const src = meshEntry.source, vc = meshEntry.vertices;
  const offs = src.morphOffsets, tids = src.morphTargetIds, dp = src.morphPosDeltas, dn = src.morphNormDeltas;
  const dCount = offs ? Math.min(offs[vc] ?? 0, tids?.length ?? 0, Math.floor((dp?.length ?? 0) / 3)) : 0;
  const dataWordOff = (vc + 1 + 3) & ~3;
  const totalWords = Math.max(4, dataWordOff + dCount * 8);
  const bytes = totalWords * 4;
  assertBufferLimit(device, bytes, 'pre-skin-csr-morphs');
  if (bytes > Math.min(MAX_SLAB_BYTES, device.limits?.maxStorageBufferBindingSize ?? MAX_SLAB_BYTES)) {
    throw new RangeError(`[Gelatin] CSR morph buffer for mesh ${meshEntry.id} (${bytes} bytes) exceeds 128 MiB storage binding limit.`);
  }
  const ab = new ArrayBuffer(bytes);
  const u32 = new Uint32Array(ab);
  const f32 = new Float32Array(ab);
  for (let v = 0; v <= vc; v++) u32[v] = offs[v] ?? dCount;
  for (let i = 0; i < dCount; i++) {
    const p = dataWordOff + i * 8, o3 = i * 3;
    u32[p] = tids[i] >>> 0;
    f32[p + 1] = dp[o3] ?? 0; f32[p + 2] = dp[o3 + 1] ?? 0; f32[p + 3] = dp[o3 + 2] ?? 0;
    if (dn && o3 + 2 < dn.length) {
      f32[p + 4] = dn[o3] ?? 0; f32[p + 5] = dn[o3 + 1] ?? 0; f32[p + 6] = dn[o3 + 2] ?? 0;
    }
    u32[p + 7] = 0;
  }
  meshEntry._csrMorphBuf?.destroy?.();
  const buf = device.createBuffer({ label: 'pre-skin-csr-morphs', size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(buf, 0, u32);
  meshEntry._csrMorphBuf = buf;
  meshEntry._csrMorphDev = device;
  meshEntry._csrMorphDataWordOff = dataWordOff;
  return { buffer: buf, dataWordOff };
}

/** Lazy CSR + >8-Morph compute runner managed by `PreSkinSystem`. */
export class PreSkinCsrRunner {
  constructor(device) {
    this.device = device;
    const C = GPUShaderStage.COMPUTE;
    this.bgl = device.createBindGroupLayout({
      label: 'pre-skin-csr-bgl',
      entries: [
        { binding: 0, visibility: C, buffer: { type: 'uniform' } },
        { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 5, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 6, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 7, visibility: C, buffer: { type: 'storage' } },
      ],
    });
    this.pipeline = device.createComputePipeline({
      label: 'pre-skin-csr-pipe',
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.bgl] }),
      compute: { module: device.createShaderModule({ label: 'pre-skin-csr-wgsl', code: PRE_SKIN_CSR_WGSL }), entryPoint: 'cs_pre_skin_csr' },
    });
    this.paramsBuf = device.createBuffer({ label: 'pre-skin-csr-params', size: 256 * 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.paramsCap = 16;
    this.weightsBuf = device.createBuffer({ label: 'pre-skin-csr-mweights', size: 1024 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.weightsCap = 1024;
    this.weightsF32 = new Float32Array(1024);
    this.zeroBuf = device.createBuffer({ label: 'pre-skin-csr-zero', size: 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this._u32 = new Uint32Array(16);
    this._retired = [];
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

  /** Upload all active morph weights for the CSR records dispatched this frame and return per-record base offsets. */
  packWeights(records) {
    let total = 0;
    const bases = new Map();
    for (const r of records) {
      const w = r.allMorphWeights ?? r.obj?.morphWeights ?? r.mesh?.source?.morphWeights;
      const n = w?.length ?? 0;
      bases.set(r, { base: total, count: n });
      total += n;
    }
    const need = Math.max(4, total);
    if (need > this.weightsCap) {
      const cap = Math.max(need, this.weightsCap * 2);
      assertBufferLimit(this.device, cap * 4, 'pre-skin-csr-mweights');
      this._retire(this.weightsBuf);
      this.weightsCap = cap;
      this.weightsF32 = new Float32Array(cap);
      this.weightsBuf = this.device.createBuffer({ label: 'pre-skin-csr-mweights', size: cap * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    }
    for (const r of records) {
      const info = bases.get(r);
      if (!info.count) continue;
      const w = r.allMorphWeights ?? r.obj?.morphWeights ?? r.mesh?.source?.morphWeights;
      for (let i = 0; i < info.count; i++) this.weightsF32[info.base + i] = w[i] ?? 0;
    }
    if (total > 0) this.device.queue.writeBuffer(this.weightsBuf, 0, this.weightsF32, 0, total);
    return bases;
  }

  ensureParams(count) {
    if (count <= this.paramsCap) return;
    this._retire(this.paramsBuf);
    this.paramsCap = Math.max(count, this.paramsCap * 2);
    this.paramsBuf = this.device.createBuffer({ label: 'pre-skin-csr-params', size: this.paramsCap * 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }

  dispatchOne(pass, world, r, outOffset, outCur, paramIdx, wInfo) {
    const d = this.device, e = r.mesh, vc = e.vertices;
    const maxBind = Math.min(MAX_SLAB_BYTES, d.limits?.maxStorageBufferBindingSize ?? MAX_SLAB_BYTES);
    const align = Math.max(256, d.limits?.minStorageBufferOffsetAlignment ?? 256);

    const vSl = computeAlignedSlice(world.vertexBuffer.size, e.baseVertex, vc, 48, maxBind, align, 'scene-vertices');
    const xSl = computeAlignedSlice(world.extraBuffer.size, e.baseVertex, vc, 16, maxBind, align, 'scene-extras');
    const oSl = computeAlignedSlice(outCur.size, outOffset, vc, 48, maxBind, align, 'pre-skin-out');

    let skinRes, hasCsrSkin = 0, relSkinBase = 0, skinDataWordOff = 0;
    if (e.hasCsrSkin) {
      const cs = ensureCsrSkinBuffer(d, e, r.skin.joints);
      skinRes = { buffer: cs.buffer, offset: 0, size: cs.buffer.size };
      hasCsrSkin = 1;
      skinDataWordOff = cs.dataWordOff;
    } else if (world.skinBuffer) {
      const sSl = computeAlignedSlice(world.skinBuffer.size, e.baseVertex, vc, 24, maxBind, align, 'scene-skin-weights');
      skinRes = { buffer: world.skinBuffer, offset: sSl.offset, size: sSl.size };
      relSkinBase = sSl.relIndex;
    } else {
      skinRes = { buffer: this.zeroBuf, offset: 0, size: 32 };
    }

    let morphRes, morphMode = 0, morphTargetCount = 0, morphRef = 0;
    if (e.hasCsrMorph) {
      const cm = ensureCsrMorphBuffer(d, e);
      morphRes = { buffer: cm.buffer, offset: 0, size: cm.buffer.size };
      morphMode = 2;
      morphTargetCount = wInfo.count;
      morphRef = cm.dataWordOff;
    } else if (e.targets.length > 0 && world.morphBuffer && e.morphRoom > 0) {
      const mSl = computeAlignedSlice(world.morphBuffer.size, e.morphAt, e.morphRoom, 16, maxBind, align, 'scene-morph-deltas');
      morphRes = { buffer: world.morphBuffer, offset: mSl.offset, size: mSl.size };
      morphMode = 1;
      morphTargetCount = e.targets.length;
      morphRef = mSl.relIndex;
    } else {
      morphRes = { buffer: this.zeroBuf, offset: 0, size: 32 };
    }

    const jOff = r.skin.at * 256, jSize = Math.min(maxBind, Math.max(64, r.skin.joints * 64));
    const u = this._u32;
    u[0] = vc; u[1] = vSl.relIndex; u[2] = xSl.relIndex; u[3] = oSl.relIndex;
    u[4] = hasCsrSkin; u[5] = relSkinBase; u[6] = skinDataWordOff; u[7] = r.skin.joints;
    u[8] = morphMode; u[9] = morphTargetCount; u[10] = morphRef; u[11] = wInfo.base;
    u[12] = wInfo.count; u[13] = u[14] = u[15] = 0;
    d.queue.writeBuffer(this.paramsBuf, paramIdx * 256, u);

    const wSize = Math.min(maxBind, this.weightsBuf.size);
    const bg = d.createBindGroup({
      layout: this.bgl,
      entries: [
        { binding: 0, resource: { buffer: this.paramsBuf, offset: paramIdx * 256, size: CSR_UNIFORM_BYTES } },
        { binding: 1, resource: { buffer: world.vertexBuffer, offset: vSl.offset, size: vSl.size } },
        { binding: 2, resource: { buffer: world.extraBuffer, offset: xSl.offset, size: xSl.size } },
        { binding: 3, resource: skinRes },
        { binding: 4, resource: { buffer: world.joints.buffer, offset: jOff, size: jSize } },
        { binding: 5, resource: { buffer: this.weightsBuf, offset: 0, size: wSize } },
        { binding: 6, resource: morphRes },
        { binding: 7, resource: { buffer: outCur, offset: oSl.offset, size: oSl.size } },
      ],
    });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(vc / 64), 1, 1);
  }

  destroy() {
    for (const b of [this.paramsBuf, this.weightsBuf, this.zeroBuf, ...this._retired]) {
      try { b?.destroy?.(); } catch { /* gone with device */ }
    }
    this._retired.length = 0;
    this.paramsBuf = this.weightsBuf = this.zeroBuf = null;
  }
}
