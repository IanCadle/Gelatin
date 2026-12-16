// @gelatin/engine/gpu/world-passes — Lazy Huge Worlds v1.4 Subsystem Orchestrator
// Dynamically imports each pillar (`ddgi-cascade`, `vsm`, `rvt`, `planet-atmo`, `scene-buffers`)
// ONLY on explicit opt-in, keeping the minimal 1-ball WebGPU bundle at 0 KB & 0 ms overhead when disabled.
import { COMMON_WGSL } from './pbr-include.mjs';
import { VERTEX_STRIDE_BYTES } from '../core/index.mjs';

const PLANET_SKY_PASS_ID = '__g4_planet_atmo_sky__';

const MAX_VSM_PAGE_DRAWS = 128;

export const VSM_PAGE_RASTER_WGSL = `
struct VsmPageUni { lightViewProj: mat4x4f, pageScaleBias: vec4f };
struct VsmInst { m0: vec4f, m1: vec4f, m2: vec4f, ids: vec4u };
@group(0) @binding(0) var<uniform> u_vp: VsmPageUni;
@group(0) @binding(1) var<storage, read> insts: array<VsmInst>;
@vertex fn vs_vsm_page(@location(0) pos: vec3f, @builtin(instance_index) ii: u32) -> @builtin(position) vec4f {
  let n = insts[ii];
  if ((n.ids.z & 1u) == 0u) { return vec4f(2.0, 2.0, 2.0, 1.0); }
  let q = vec4f(pos, 1.0);
  let wp = vec3f(dot(n.m0, q), dot(n.m1, q), dot(n.m2, q));
  let sc = u_vp.lightViewProj * vec4f(wp, 1.0);
  let sb = u_vp.pageScaleBias;
  return vec4f(sc.x * sb.x + sb.y, sc.y * sb.x + sb.z, sc.z, sc.w);
}
`;

export function buildPlanetSkyPassWgsl(planetIncludeWgsl) {
  return `${COMMON_WGSL}
${planetIncludeWgsl}
@group(0) @binding(0) var<uniform> u_frame: FrameUniforms;
@group(1) @binding(0) var<uniform> u_atmo: PlanetAtmoUniforms;
@group(1) @binding(1) var skyViewTex: texture_2d<f32>;
@group(1) @binding(2) var lutSamp: sampler;

struct PlanetSkyOut {
  @builtin(position) clipPos: vec4f,
  @location(0) ndc: vec2f,
};

@vertex fn vs_planet_sky(@builtin(vertex_index) vi: u32) -> PlanetSkyOut {
  let p = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
  let ndc = p * 2.0 - vec2f(1.0);
  return PlanetSkyOut(vec4f(ndc, 0.0, 1.0), ndc);
}

fn evalPlanetSkyColor(ndc: vec2f) -> vec3f {
  let rd = planetSafeNormalize(
    u_atmo.camFwdFov.xyz + ndc.x * u_atmo.camRightNear.xyz + ndc.y * u_atmo.camUpFar.xyz,
    vec3f(0.0, 0.0, -1.0)
  );
  let sunDir = planetSafeNormalize(u_atmo.sunDirPower.xyz, vec3f(0.4, 0.5, 0.7));
  let sky = samplePlanetSkyView(skyViewTex, lutSamp, rd, u_atmo);
  let sunDisk = evaluateOrbitalSunDisk(rd, sunDir, sky.a, u_atmo);
  return max(sky.rgb + sunDisk, vec3f(0.0));
}

@fragment fn fs_planet_sky(i: PlanetSkyOut) -> @location(0) vec4f {
  return vec4f(evalPlanetSkyColor(i.ndc), 1.0);
}

@fragment fn fs_planet_sky_direct(i: PlanetSkyOut) -> @location(0) vec4f {
  let col = evalPlanetSkyColor(i.ndc);
  return vec4f(directTm(col, i.clipPos.xy, u_frame.viewport.zw, u_frame.renderParams.x, u_frame.renderParams.w, (u_frame.modeParams.w >> 24u) & 3u), 1.0);
}
`;
}

export class HugeWorldPasses {
  constructor(renderer) {
    this.r = renderer;
    this.ddgi = null;
    this.vsm = null;
    this.rvt = null;
    this.planetAtmo = null;
    this.ddgiActive = false;
    this.vsmActive = false;
    this.rvtActive = false;
    this.planetAtmoActive = false;
    this._planetCenter64 = null;
    this._readbackSlot = 0;
    this._depthReq = false;
    this._req = { gi: 0, vsm: 0, rvt: 0, atmo: 0 };
    this._disposed = false;

    // Lazy DDGI CWBVH cache + incremental GPU TLAS refitter (zero BLAS rebuild on transform/RTE changes!)
    this._sceneBufMod = null;
    this._ddgiBvh = null;
    this._ddgiXformKey = '';
    this._ddgiTopoRecs = [];
    this._ddgiObjScratch = [];
    this._ddgiTlasBuilder = null;
    this.ddgiBvhRebuilds = 0;
    this.ddgiTlasRefits = 0;

    // Lazy VSM page rasterizer & non-blocking feedback readback
    this._vsmPagePipe = null;
    this._vsmPageBgl = null;
    this._vsmPageUniBuf = null;
    this._vsmPageUniData = new Float32Array(MAX_VSM_PAGE_DRAWS * 64);
    this._vsmPageBg = null;
    this._vsmPageBgInstBuf = null;
    this._vsmReadback = null;
    this._vsmReading = false;
    this._vsmPendingReqs = [];
    this._vsmSeeded = false;

    // Lazy RVT non-blocking feedback readback & initial tile seeding
    this._rvtReading = [false, false];
    this._rvtCopied = [false, false];
    this._rvtSeededKey = '';
  }

  get needsDepth() {
    return Boolean(this.vsmActive || this.rvtActive);
  }

  _syncDepthReq() {
    const want = this.needsDepth;
    if (want !== this._depthReq) {
      this._depthReq = want;
      this.r.requestDepthResolve?.(want);
    }
  }

  _freeDdgiBvh() {
    this._ddgiBvh?.destroy?.();
    this._ddgiBvh = null;
    this._ddgiXformKey = '';
    this._ddgiTopoRecs = [];
    this._ddgiObjScratch = [];
    this._ddgiTlasBuilder?.destroy?.();
    this._ddgiTlasBuilder = null;
  }

  _freeVsmExtras() {
    this._vsmPageUniBuf?.destroy?.();
    this._vsmReadback?.destroy?.();
    this._vsmPageUniBuf = null;
    this._vsmReadback = null;
    this._vsmPagePipe = null;
    this._vsmPageBgl = null;
    this._vsmPageBg = null;
    this._vsmPageBgInstBuf = null;
    this._vsmReading = false;
    this._vsmPendingReqs = [];
    this._vsmSeeded = false;
  }

  async setGI(mode, opts = {}) {
    const r = this.r;
    if (this._disposed || r.disposed) return null;
    const turn = ++this._req.gi;
    const enable = mode === 'ddgi' || mode === true || (typeof mode === 'object' && mode !== null && mode.mode === 'ddgi');
    if (!enable) {
      if (this.ddgi || this.ddgiActive) {
        this._freeDdgiBvh();
        this.ddgi?.dispose?.();
        this.ddgi = null;
        this.ddgiActive = false;
        r._syncDdgiState?.();
      }
      return null;
    }
    const dev = r.device;
    if (!dev || r.deviceLost) return null;
    const cfg = typeof mode === 'object' && mode !== null ? { ...mode, ...opts } : (opts ?? {});
    const [{ CascadedDdgiSystem, DDGI_SAMPLE_INCLUDE_WGSL }, sceneBufMod] = await Promise.all([
      import('./ddgi-cascade.mjs'),
      this._sceneBufMod ? Promise.resolve(this._sceneBufMod) : import('./scene-buffers.mjs'),
    ]);
    if (this._disposed || r.disposed || r.deviceLost || r.device !== dev || turn !== this._req.gi) return null;
    this._sceneBufMod = sceneBufMod;
    this._freeDdgiBvh();
    this.ddgi?.dispose?.();
    this.ddgi = new CascadedDdgiSystem(dev, cfg);
    this.ddgiActive = true;
    const startIdx = DDGI_SAMPLE_INCLUDE_WGSL.indexOf('const DDGI_PI');
    const endIdx = DDGI_SAMPLE_INCLUDE_WGSL.indexOf('@group(0) @binding(23)');
    if (startIdx >= 0 && endIdx > startIdx) {
      r._pipes?.setDdgiWgsl?.(DDGI_SAMPLE_INCLUDE_WGSL.slice(startIdx, endIdx));
    }
    r._syncDdgiState?.();
    return this.ddgi;
  }

  async setVsm(opts = true) {
    const r = this.r;
    if (this._disposed || r.disposed) return null;
    const turn = ++this._req.vsm;
    if (!opts || opts === 'off') {
      if (this.vsm || this.vsmActive) {
        this._freeVsmExtras();
        this.vsm?.dispose?.();
        this.vsm = null;
        this.vsmActive = false;
        this._syncDepthReq();
        r.opts.onNeedsFrame?.();
      }
      return null;
    }
    const dev = r.device;
    if (!dev || r.deviceLost) return null;
    const cfg = typeof opts === 'object' ? opts : {};
    const { VirtualShadowMapSystem } = await import('./vsm.mjs');
    if (this._disposed || r.disposed || r.deviceLost || r.device !== dev || turn !== this._req.vsm) return null;
    this._freeVsmExtras();
    this.vsm?.dispose?.();
    this.vsm = new VirtualShadowMapSystem(dev, { isMobile: r._isMobileTbdr, ...cfg });
    this.vsmActive = true;
    this._syncDepthReq();
    r.opts.onNeedsFrame?.();
    return this.vsm;
  }

  async setRvt(opts = true) {
    const r = this.r;
    if (this._disposed || r.disposed) return null;
    const turn = ++this._req.rvt;
    if (!opts || opts === 'off') {
      if (this.rvt || this.rvtActive) {
        this.rvt?.dispose?.();
        this.rvt = null;
        this.rvtActive = false;
        this._rvtReading = [false, false];
        this._rvtCopied = [false, false];
        this._rvtSeededKey = '';
        this._syncDepthReq();
        r.opts.onNeedsFrame?.();
      }
      return null;
    }
    const dev = r.device;
    if (!dev || r.deviceLost) return null;
    const cfg = typeof opts === 'object' ? opts : {};
    const { RuntimeVirtualTextureSystem } = await import('./rvt.mjs');
    if (this._disposed || r.disposed || r.deviceLost || r.device !== dev || turn !== this._req.rvt) return null;
    this.rvt?.dispose?.();
    this.rvt = new RuntimeVirtualTextureSystem(dev, cfg);
    this._rvtReading = [false, false];
    this._rvtCopied = [false, false];
    this._rvtSeededKey = '';
    this.rvtActive = true;
    this._syncDepthReq();
    r.opts.onNeedsFrame?.();
    return this.rvt;
  }

  async setPlanetAtmosphere(opts = true) {
    const r = this.r;
    if (this._disposed || r.disposed) return null;
    const turn = ++this._req.atmo;
    if (!opts || opts === 'off') {
      if (this.planetAtmo || this.planetAtmoActive) {
        r.removeCustomPass?.(PLANET_SKY_PASS_ID);
        this.planetAtmo?.dispose?.();
        this.planetAtmo = null;
        this.planetAtmoActive = false;
        this._planetCenter64 = null;
        r.opts.onNeedsFrame?.();
      }
      return null;
    }
    const dev = r.device;
    if (!dev || r.deviceLost) return null;
    const cfg = typeof opts === 'object' ? opts : {};
    const { PlanetaryAtmosphereSystem, PLANET_ATMO_SAMPLE_INCLUDE_WGSL } = await import('./planet-atmo.mjs');
    if (this._disposed || r.disposed || r.deviceLost || r.device !== dev || turn !== this._req.atmo) return null;
    r.removeCustomPass?.(PLANET_SKY_PASS_ID);
    this.planetAtmo?.dispose?.();
    const atmo = new PlanetaryAtmosphereSystem(dev, cfg);
    this.planetAtmo = atmo;
    this._planetCenter64 = cfg.planetCenter64 ?? null;
    this.planetAtmoActive = true;
    const F = GPUShaderStage.FRAGMENT;
    const skyWgsl = buildPlanetSkyPassWgsl(PLANET_ATMO_SAMPLE_INCLUDE_WGSL);
    r.addRenderPass({
      id: PLANET_SKY_PASS_ID,
      stage: 'postOpaque',
      depthWrite: false,
      depthCompare: 'equal',
      includeFrameBindGroup: true,
      wgsl: skyWgsl,
      vertexEntry: 'vs_planet_sky',
      fragmentEntry: 'fs_planet_sky',
      directFragmentEntry: 'fs_planet_sky_direct',
      bindGroupLayoutEntries: [
        { binding: 0, visibility: F, buffer: { type: 'uniform' } },
        { binding: 1, visibility: F, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 2, visibility: F, sampler: { type: 'filtering' } },
      ],
      createResources({ device, bindGroupLayout }) {
        const bg = device.createBindGroup({
          layout: bindGroupLayout,
          entries: [
            { binding: 0, resource: { buffer: atmo.uniformBuf } },
            { binding: 1, resource: atmo.skyViewView },
            { binding: 2, resource: atmo.lutSampler },
          ],
        });
        return { bg };
      },
      draw(pass, { resources }) {
        if (!atmo.disposed && resources?.bg) {
          pass.setBindGroup(1, resources.bg);
          pass.draw(3);
        }
      },
    });
    r.opts.onNeedsFrame?.();
    return this.planetAtmo;
  }

  getDdgiBindings() {
    if (!this.ddgiActive || !this.ddgi || this.ddgi._disposed) return null;
    return {
      irrView: this.ddgi.ddgiIrrView,
      distView: this.ddgi.ddgiDistView,
      uniformBuf: this.ddgi.cascadeUniformBuf,
    };
  }

  _ensureDdgiBvh(rte64, enc = null) {
    const r = this.r, w = r._world;
    if (!w || !this._sceneBufMod?.sceneToBuffers || !r.device) return null;
    if (w._dirtyPosPlans?.size) w.flushPendingPositions();
    const ox = rte64[0] || 0, oy = rte64[1] || 0, oz = rte64[2] || 0;
    const xformKey = `${w.shadowVersion}:${r._floatingOrigin.epoch}`;
    const list = w.records.list;

    // Fast topology check: same visible records, mesh sources, and material slots -> incremental TLAS refit (0 BLAS rebuilds!)
    let visCount = 0;
    let topoSame = Boolean(this._ddgiBvh && this._ddgiTopoRecs.length > 0);
    for (let i = 0; i < list.length; i++) {
      const rec = list[i];
      if (!rec.visible || !rec.mesh?.source?.positions) continue;
      if (topoSame) {
        const prev = this._ddgiTopoRecs[visCount];
        if (!prev || prev.rec !== rec || prev.mesh !== rec.mesh.source || prev.matSlot !== (rec.material?.slot ?? -1)) topoSame = false;
      }
      visCount++;
    }
    if (visCount === 0) { if (this._ddgiBvh) this._freeDdgiBvh(); return null; }
    if (topoSame && visCount !== this._ddgiTopoRecs.length) topoSame = false;

    if (topoSame) {
      if (this._ddgiXformKey === xformKey) return this._ddgiBvh;
      for (let i = 0; i < visCount; i++) {
        const rec = this._ddgiTopoRecs[i].rec;
        const m = this._ddgiObjScratch[i].matrix;
        m.set(rec.matrix);
        m[12] = rec.pos64[0] - ox;
        m[13] = rec.pos64[1] - oy;
        m[14] = rec.pos64[2] - oz;
      }
      if (enc && this._sceneBufMod.GpuTlasBuilder && !this._ddgiTlasBuilder) {
        this._ddgiTlasBuilder = new this._sceneBufMod.GpuTlasBuilder(r.device, { initialCapacity: visCount });
      }
      this._sceneBufMod.refitPackedSceneTransforms(this._ddgiBvh, this._ddgiObjScratch, {
        device: r.device,
        encoder: enc,
        tlasBuilder: this._ddgiTlasBuilder,
      });
      this._ddgiXformKey = xformKey;
      this.ddgiTlasRefits++;
      return this._ddgiBvh;
    }

    // Topology changed (added/removed/mesh swapped/material changed): full CWBVH BLAS + TLAS build.
    this._freeDdgiBvh();
    const topoRecs = [];
    const objects = [];
    for (let i = 0; i < list.length; i++) {
      const rec = list[i];
      if (!rec.visible || !rec.mesh?.source?.positions) continue;
      const m = new Float32Array(rec.matrix);
      m[12] = rec.pos64[0] - ox;
      m[13] = rec.pos64[1] - oy;
      m[14] = rec.pos64[2] - oz;
      const lk = rec.material?.look;
      topoRecs.push({ rec, mesh: rec.mesh.source, matSlot: rec.material?.slot ?? -1 });
      objects.push({
        id: rec.id,
        mesh: rec.mesh.source,
        matrix: m,
        material: lk ? {
          color: lk.color,
          roughness: lk.roughness,
          metallic: lk.metallic,
          emissive: lk.emissive,
          emissiveIntensity: lk.emissiveStrength ?? lk.emissiveIntensity ?? 0,
        } : undefined,
      });
    }
    const packed = this._sceneBufMod.sceneToBuffers({ objects }, { device: r.device });
    this._ddgiBvh = packed;
    this._ddgiTopoRecs = topoRecs;
    this._ddgiObjScratch = objects;
    this._ddgiXformKey = xformKey;
    this.ddgiBvhRebuilds++;
    return packed;
  }

  _ensureVsmPageRaster() {
    const r = this.r, dev = r.device;
    if (this._vsmPagePipe || !dev) return;
    const V = GPUShaderStage.VERTEX;
    this._vsmPageBgl = dev.createBindGroupLayout({
      label: 'vsm-page-raster-bgl',
      entries: [
        { binding: 0, visibility: V, buffer: { type: 'uniform', hasDynamicOffset: true } },
        { binding: 1, visibility: V, buffer: { type: 'read-only-storage' } },
      ],
    });
    const mod = dev.createShaderModule({ label: 'vsm-page-raster', code: VSM_PAGE_RASTER_WGSL });
    this._vsmPagePipe = dev.createRenderPipeline({
      label: 'vsm-page-raster-pipe',
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this._vsmPageBgl] }),
      vertex: {
        module: mod,
        entryPoint: 'vs_vsm_page',
        buffers: [{
          arrayStride: VERTEX_STRIDE_BYTES,
          stepMode: 'vertex',
          attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }],
        }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less-equal', depthBias: 2, depthBiasSlopeScale: 1.5 },
    });
    this._vsmPageUniBuf = dev.createBuffer({ label: 'vsm-page-mats', size: MAX_VSM_PAGE_DRAWS * 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this._vsmReadback = dev.createBuffer({ label: 'vsm-req-readback', size: this.vsm.reqBitmaskBuf.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  }

  encodePreOpaque(enc, ctx) {
    if (this._disposed) return;
    const r = this.r;
    const e = r._settings.environment;
    const eye64 = ctx.eye64 ?? r._eye64;
    const rte64 = ctx.rteOrigin64 ?? r._rteOrigin;

    if (this.planetAtmoActive && this.planetAtmo && !this.planetAtmo.disposed) {
      const f = r._fF;
      this.planetAtmo.updatePlanetFrame({
        eye64,
        planetCenter64: this._planetCenter64,
        planetRadiusKm: this.planetAtmo.params.planetRadiusKm,
        atmoTopKm: this.planetAtmo.params.atmoTopKm,
        sunDir: e.sunDir,
        sunColor: e.sunColor,
        sunPower: e.sunIntensity,
        ambientScale: e.ambientIntensity,
        camFwd: [f[60], f[61], f[62]],
        camRightSpan: [f[52], f[53], f[54]],
        camUpSpan: [f[56], f[57], f[58]],
      });
      this.planetAtmo.encodeLutPasses(enc);
    }

    if (this.vsmActive && this.vsm && !this.vsm._disposed) {
      const reqPages = this._vsmPendingReqs.length ? this._vsmPendingReqs.splice(0) : null;
      const seed = !this._vsmSeeded ? [] : null;
      if (seed) {
        this._vsmSeeded = true;
        for (let l = 0; l < Math.min(3, this.vsm.levels); l++) {
          for (let ty = 31; ty <= 32; ty++) for (let tx = 31; tx <= 32; tx++) seed.push({ level: l, tx, ty });
        }
      }
      const combined = reqPages && seed ? [...seed, ...reqPages] : (reqPages ?? seed);
      const upd = this.vsm.update(eye64, e.sunDir, rte64, { width: ctx.width, height: ctx.height, requestedPages: combined ?? undefined });
      const w = r._world;
      if (upd?.pendingOps?.length && w?.vertexBuffer && w?.indexBuffer && w?.instances?.buffer && w.lists?.shadow?.length) {
        this._ensureVsmPageRaster();
        const pps = this.vsm.pool.pagesPerSide;
        const slotMap = new Map();
        let slots = 0;
        for (let i = 0; i < upd.pendingOps.length && slots < MAX_VSM_PAGE_DRAWS; i++) {
          const op = upd.pendingOps[i];
          if (op.op !== 'renderStatic' && op.op !== 'renderDynamic') continue;
          const ld = this.vsm.currentClipmap?.levels?.[op.level];
          if (!ld) continue;
          const base = slots * 64;
          const vpX = (((op.tx - ld.originModX) % pps) + pps) % pps;
          const vpY = (((op.ty - ld.originModY) % pps) + pps) % pps;
          this._vsmPageUniData.set(ld.lightViewProj, base);
          this._vsmPageUniData[base + 16] = pps;
          this._vsmPageUniData[base + 17] = (pps - 1) - 2 * vpX;
          this._vsmPageUniData[base + 18] = 2 * vpY - (pps - 1);
          this._vsmPageUniData[base + 19] = 0;
          slotMap.set(op, slots++);
        }
        if (slots > 0) {
          r.device.queue.writeBuffer(this._vsmPageUniBuf, 0, this._vsmPageUniData.subarray(0, slots * 64));
        }
        if (!this._vsmPageBg || this._vsmPageBgInstBuf !== w.instances.buffer) {
          this._vsmPageBgInstBuf = w.instances.buffer;
          this._vsmPageBg = r.device.createBindGroup({
            layout: this._vsmPageBgl,
            entries: [
              { binding: 0, resource: { buffer: this._vsmPageUniBuf, offset: 0, size: 80 } },
              { binding: 1, resource: { buffer: w.instances.buffer } },
            ],
          });
        }
        const shadowItems = w.lists.shadow;
        this.vsm.encodeShadowPasses(enc, (rp, op) => {
          const slot = slotMap.get(op);
          if (slot === undefined) return;
          rp.setPipeline(this._vsmPagePipe);
          rp.setBindGroup(0, this._vsmPageBg, [slot * 256]);
          rp.setVertexBuffer(0, w.vertexBuffer);
          let curIdxFmt = null;
          for (let i = 0; i < shadowItems.length; i++) {
            const it = shadowItems[i];
            if (!it.n || it.sk) continue;
            const fmt = it.mesh.indexFormat ?? 'uint32';
            if (fmt !== curIdxFmt) { curIdxFmt = fmt; rp.setIndexBuffer(fmt === 'uint16' ? w.indexBuffer16 : w.indexBuffer, fmt); }
            rp.drawIndexed(it.mesh.count, it.n, it.mesh.firstIndex, it.mesh.baseVertex, it.first);
          }
        });
      } else {
        this.vsm.encodeShadowPasses(enc);
      }
    }

    if (this.rvtActive && this.rvt && !this.rvt._disposed) {
      this.rvt.updateCamera(eye64, rte64);
      const seedKey = `${Math.floor(eye64[0] / this.rvt.baseTileMeters)}:${Math.floor(eye64[2] / this.rvt.baseTileMeters)}`;
      if (seedKey !== this._rvtSeededKey) {
        this._rvtSeededKey = seedKey;
        const n = this.rvt.indirectionSize;
        const c = n >> 1;
        for (let m = 0; m < Math.min(3, this.rvt.mipCount); m++) {
          const ox = this.rvt._windowOriginX[m] + c;
          const oz = this.rvt._windowOriginY[m] + c;
          for (let dy = -1; dy <= 0; dy++) for (let dx = -1; dx <= 0; dx++) this.rvt._enqueueTile(m, ox + dx, oz + dy, 100 - m);
        }
      }
      const jobs = this.rvt.dequeueBakeBatch();
      if (jobs.length > 0) this.rvt.encodeBakePass(enc, jobs, { timeSec: ctx.time });
      if (this.rvt.gpu?.worldUniBuf) {
        r.device.queue.writeBuffer(this.rvt.gpu.worldUniBuf, 0, this.rvt.packWorldUniforms());
      }
      this.rvt.uploadPageTables();
    }

    if (this.ddgiActive && this.ddgi && !this.ddgi._disposed) {
      const bvh = this._ensureDdgiBvh(rte64, enc);
      this.ddgi.updateOrigin64(eye64, rte64, {
        sunDir: e.sunDir,
        sunColor: e.sunColor,
        sunPower: e.sunIntensity,
        ambStrength: e.ambientIntensity,
        skyZenith: e.skyZenith,
        skyHorizon: e.skyHorizon,
        tlasInstanceCount: bvh?.instanceCount ?? 0,
      });
      if (bvh?.gpu) {
        this.ddgi.encodeTracePass(enc, bvh.gpu, this.vsmActive ? this.vsm : null);
      }
      this.ddgi.encodeUpdatePass(enc);
    }
  }

  encodePostDepth(enc, ctx, depthView) {
    if (this._disposed || !depthView) return;
    const r = this.r;
    if (this.vsmActive && this.vsm && !this.vsm._disposed) {
      this.vsm.encodeMarkPass(enc, depthView, ctx.frameUniformBuffer, ctx.width, ctx.height);
      if (this._vsmReadback && !this._vsmReading && (this._vsmReadback.mapState ?? 'unmapped') === 'unmapped' && typeof enc.copyBufferToBuffer === 'function') {
        enc.copyBufferToBuffer(this.vsm.reqBitmaskBuf, 0, this._vsmReadback, 0, this.vsm.reqBitmaskBuf.size);
        this._vsmReading = true;
        const rb = this._vsmReadback;
        r.device.queue.onSubmittedWorkDone?.().then(() => {
          if (this._disposed || rb.destroyed || (rb.mapState ?? 'unmapped') !== 'unmapped') { this._vsmReading = false; return; }
          return rb.mapAsync(GPUMapMode.READ).then(() => {
            if (!this._disposed && this.vsm && !this.vsm._disposed) {
              const bits = new Uint32Array(rb.getMappedRange().slice(0));
              const reqs = [];
              for (let w = 0; w < bits.length && reqs.length < 64; w++) {
                let m = bits[w] >>> 0;
                while (m !== 0 && reqs.length < 64) {
                  const lsb = m & -m;
                  const bit = 31 - Math.clz32(lsb);
                  m ^= lsb;
                  const key = (w << 5) | bit;
                  const level = key >>> 12;
                  const ty = (key >>> 6) & 63;
                  const tx = key & 63;
                  if (level < this.vsm.levels) reqs.push({ level, tx, ty });
                }
              }
              if (reqs.length) this._vsmPendingReqs = reqs;
            }
            rb.unmap();
          });
        }).catch(() => { /* device lost or disposed during VSM readback */ }).finally(() => { this._vsmReading = false; });
      }
    }
    if (this.rvtActive && this.rvt && !this.rvt._disposed) {
      const slot = (this._readbackSlot++) & 1;
      this.rvt.encodeFeedbackPass(enc, depthView, r._invViewProj, ctx.width, ctx.height, { readbackSlot: slot });
      const rb = this.rvt.gpu?.feedbackReadback?.[slot];
      if (rb && !this._rvtReading[slot] && (rb.mapState ?? 'unmapped') === 'unmapped') {
        this._rvtReading[slot] = true;
        r.device.queue.onSubmittedWorkDone?.().then(() => {
          if (this._disposed || rb.destroyed || (rb.mapState ?? 'unmapped') !== 'unmapped') { this._rvtReading[slot] = false; return; }
          return rb.mapAsync(GPUMapMode.READ).then(() => {
            if (!this._disposed && this.rvt && !this.rvt._disposed) {
              const keys = new Uint32Array(rb.getMappedRange().slice(0));
              this.rvt.processFeedbackKeys(keys);
            }
            rb.unmap();
          });
        }).catch(() => { /* device lost or disposed during RVT feedback readback */ }).finally(() => { this._rvtReading[slot] = false; });
      }
    }
  }

  getState() {
    return {
      ddgi: this.ddgi,
      vsm: this.vsm,
      rvt: this.rvt,
      planetAtmo: this.planetAtmo,
      ddgiActive: this.ddgiActive,
      vsmActive: this.vsmActive,
      rvtActive: this.rvtActive,
      planetAtmoActive: this.planetAtmoActive,
      ddgiBvhRebuilds: this.ddgiBvhRebuilds,
      ddgiTlasRefits: this.ddgiTlasRefits,
    };
  }

  destroy() {
    if (this._disposed) return;
    this._disposed = true;
    this.r.removeCustomPass?.(PLANET_SKY_PASS_ID);
    this._freeDdgiBvh();
    this._freeVsmExtras();
    for (const sys of [this.ddgi, this.vsm, this.rvt, this.planetAtmo]) {
      try { sys?.dispose?.(); } catch { /* GPU resources may already be released with device */ }
    }
    this.ddgi = this.vsm = this.rvt = this.planetAtmo = null;
    this.ddgiActive = this.vsmActive = this.rvtActive = this.planetAtmoActive = false;
    this._syncDepthReq();
  }
}
