// @gelatin/engine/gpu/phase3-ext — Lazy-loaded Phase 1.5 / 3 / 4A Subsystem Orchestrator
// Zero bytes in the minimal 1-ball WebGPU bundle; dynamically imports each feature chunk ONLY when enabled!

export class Phase3Extension {
  constructor(host) {
    this.host = host;
    this.needsHdr = false;
    this.state = {
      taau: null, xegtao: null, froxelFog: null, decals: null, areaLights: null,
      dof: null, reflectionProbes: null, style: null, gi: null, oceanIfft: null,
      preSkin: null, autoExposure: null, pathTracer: null,
    };
    this.motionPass = null;
    this.preSkinSystem = null;
    this._areaLightList = [];
  }

  _updateNeedsHdr() {
    this.needsHdr = Boolean(this.motionPass);
  }

  async configure(name, arg) {
    const device = this.host.getDevice();
    if (!device) return null;
    const caps = this.host.getCaps();
    const targets = this.host.getTargets();

    if (name === 'taau') {
      this.state.taau?.destroy?.(); this.state.taau = null;
      if (!arg) { this._updateNeedsHdr(); return null; }
      const { TaauUpscaler } = await import('./taau.mjs');
      const opts = typeof arg === 'object' ? arg : { preset: typeof arg === 'string' ? arg : 'quality' };
      const mode = opts.mode ?? (caps.isMobileTbdr ? 'sgsr2' : 'taau');
      this.state.taau = new TaauUpscaler(device, { ...opts, mode, displayWidth: targets.width, displayHeight: targets.height });
      this.host.requestMotionVectors(true);
      this._updateNeedsHdr();
      this.host.onNeedsFrame();
      return this.state.taau;
    }

    if (name === 'xegtao') {
      this.state.xegtao?.destroy?.(); this.state.xegtao = null;
      if (!arg) { this._updateNeedsHdr(); return null; }
      const { XeGtaoPass } = await import('./xegtao.mjs');
      const opts = typeof arg === 'object' ? arg : {};
      this.state.xegtao = new XeGtaoPass(device, { width: targets.width, height: targets.height, ...opts });
      this._updateNeedsHdr();
      this.host.onNeedsFrame();
      return this.state.xegtao;
    }

    if (name === 'froxelFog') {
      this.state.froxelFog?.destroy?.(); this.state.froxelFog = null;
      if (!arg) { this._updateNeedsHdr(); return null; }
      const { FroxelFogPass } = await import('./froxel-fog.mjs');
      const opts = typeof arg === 'object' ? arg : {};
      this.state.froxelFog = new FroxelFogPass(device, opts);
      this._updateNeedsHdr();
      this.host.onNeedsFrame();
      return this.state.froxelFog;
    }

    if (name === 'decals') {
      const list = Array.isArray(arg) ? arg : (Array.isArray(arg?.items) ? arg.items : []);
      if (!list.length) { this.state.decals?.destroy?.(); this.state.decals = null; return null; }
      const { DecalManager } = await import('./ltc-decals.mjs');
      this.state.decals?.destroy?.();
      const mgr = new DecalManager();
      for (const d of list) mgr.addDecal({ ...d, position: d.position ?? d.pos ?? [0, 0, 0], rotation: d.rotation ?? d.rot ?? [0, 0, 0] });
      mgr.upload(device);
      this.state.decals = mgr;
      this.host.onNeedsFrame();
      return mgr;
    }

    if (name === 'areaLights') {
      this._areaLightList = Array.isArray(arg) ? arg : (Array.isArray(arg?.items) ? arg.items : []);
      if (!this._areaLightList.length) { this.state.areaLights?.destroy?.(); this.state.areaLights = null; return null; }
      const { createLtcLutTextures } = await import('./ltc-decals.mjs');
      this.state.areaLights ??= createLtcLutTextures(device);
      this.host.onNeedsFrame();
      return { lut: this.state.areaLights, lights: this._areaLightList };
    }

    if (name === 'dof') {
      this.state.dof?.destroy?.(); this.state.dof = null;
      if (!arg) { this._updateNeedsHdr(); return null; }
      const { BokehDofPass } = await import('./ltc-decals.mjs');
      const opts = typeof arg === 'object' ? arg : {};
      this.state.dof = new BokehDofPass(device, { width: targets.width, height: targets.height, ...opts });
      this._updateNeedsHdr();
      this.host.onNeedsFrame();
      return this.state.dof;
    }

    if (name === 'cameraExposure') {
      const { computePhysicalExposure } = await import('./ltc-decals.mjs');
      const res = computePhysicalExposure(typeof arg === 'object' ? arg : {});
      if (Number.isFinite(res?.exposure)) this.host.setExposure(res.exposure);
      return res;
    }

    if (name === 'autoExposure') {
      this.state.autoExposure?.destroy?.(); this.state.autoExposure = null;
      if (!arg) { this._updateNeedsHdr(); return null; }
      const { AutoExposurePass } = await import('./ltc-decals.mjs');
      this.state.autoExposure = new AutoExposurePass(device, typeof arg === 'object' ? arg : { enabled: true });
      this._updateNeedsHdr();
      return this.state.autoExposure;
    }

    if (name === 'reflectionProbes') {
      const list = Array.isArray(arg) ? arg : (Array.isArray(arg?.items) ? arg.items : []);
      if (!list.length) { this.state.reflectionProbes?.destroy?.(); this.state.reflectionProbes = null; return null; }
      const { LocalProbePool } = await import('./ssr-probes.mjs');
      this.state.reflectionProbes?.destroy?.();
      const pool = new LocalProbePool();
      for (const p of list) pool.addProbe(p);
      pool.upload(device);
      this.state.reflectionProbes = pool;
      this.host.onNeedsFrame();
      return pool;
    }

    if (name === 'style') {
      const mode = typeof arg === 'string' ? arg : arg?.mode;
      if (!mode || mode === 'pbr') {
        this.state.style?.destroy?.(); this.state.style = null;
        this._updateNeedsHdr();
        return null;
      }
      const mod = await import('./style-toon.mjs');
      this.state.style?.destroy?.();
      const opts = typeof arg === 'object' ? arg : { mode };
      this.state.style = mod.StylizedOutlinePass ? new mod.StylizedOutlinePass(device, { width: targets.width, height: targets.height, ...opts }) : { mode, opts };
      this._updateNeedsHdr();
      this.host.onNeedsFrame();
      return this.state.style;
    }

    if (name === 'gi') {
      this.state.gi?.destroy?.(); this.state.gi = null;
      if (!arg) return null;
      const { createDdgiSystem } = await import('./gi-probes.mjs');
      const src = arg?.volumes ?? this.host.getScene() ?? [];
      this.state.gi = createDdgiSystem(device, src, typeof arg === 'object' ? arg : {});
      this.host.onNeedsFrame();
      return this.state.gi;
    }

    if (name === 'oceanIfft') {
      this.state.oceanIfft?.destroy?.(); this.state.oceanIfft = null;
      if (!arg) return null;
      const { OceanIfftSimulation } = await import('./ocean-ifft.mjs');
      this.state.oceanIfft = new OceanIfftSimulation(device, typeof arg === 'object' ? arg : {});
      this.host.onNeedsFrame();
      return this.state.oceanIfft;
    }

    if (name === 'preSkin') {
      this.preSkinSystem?.destroy?.(); this.preSkinSystem = null;
      this.motionPass?.destroy?.(); this.motionPass = null;
      if (!arg) { this._updateNeedsHdr(); return null; }
      const { PreSkinSystem, MotionVectorPass } = await import('./pre-skin.mjs');
      this.preSkinSystem = new PreSkinSystem(device);
      if (targets.mainSceneBindGroupLayout) {
        // Must match VertexInCol (@location 0..5 across vertexBuffer + extraBuffer) used by vs_motion_rigid!
        const vb = [
          {
            arrayStride: 48, stepMode: 'vertex',
            attributes: [
              { shaderLocation: 0, offset: 0, format: 'float32x3' },
              { shaderLocation: 1, offset: 12, format: 'float32x3' },
              { shaderLocation: 2, offset: 24, format: 'float32x2' },
              { shaderLocation: 3, offset: 32, format: 'float32x4' },
            ],
          },
          {
            arrayStride: 12, stepMode: 'vertex',
            attributes: [
              { shaderLocation: 4, offset: 0, format: 'unorm8x4' },
              { shaderLocation: 5, offset: 4, format: 'float32x2' },
            ],
          },
        ];
        this.motionPass = new MotionVectorPass(device, targets.mainSceneBindGroupLayout, vb);
      }
      this.host.requestMotionVectors(true);
      this._updateNeedsHdr();
      return { preSkinSystem: this.preSkinSystem, motionPass: this.motionPass };
    }

    if (name === 'pathTrace') {
      const { camera, opts = {} } = arg ?? {};
      const [{ sceneToBuffers }, { BoundedPathTracer }] = await Promise.all([import('./scene-buffers.mjs'), import('./pathtrace.mjs')]);
      const scene = opts.scene ?? this.host.getScene() ?? { objects: [] };
      const packed = sceneToBuffers(scene, opts);
      this.state.pathTracer?.packedScene?.destroy?.();
      this.state.pathTracer?.destroy?.();
      const pt = new BoundedPathTracer(device, { width: opts.width ?? targets.width, height: opts.height ?? targets.height, ...opts });
      pt.setScene(packed);
      this.state.pathTracer = pt;
      if (camera) {
        const enc = device.createCommandEncoder();
        pt.renderSlice(enc, { ...camera, eye: camera.eye ?? camera.pos ?? camera.position }, opts);
        device.queue.submit([enc.finish()]);
      }
      return pt;
    }

    return null;
  }

  motionCtx(renderer, ctx) {
    const targets = this.host.getTargets();
    const world = this.host.getWorld();
    return {
      frameMatBg: targets.mainSceneBindGroup,
      depthView: targets.resolvedDepthView ?? targets.depthView,
      motionView: targets.motionView,
      prevInstanceBuf: this.preSkinSystem?.prevInstanceBuf ?? null,
      world,
      time: ctx.time,
      renderer,
    };
  }

  encode(enc, ctx) {
    let calls = 0;
    const targets = this.host.getTargets();
    if (this.state.oceanIfft?.update) {
      this.state.oceanIfft.update(enc, ctx.time);
      calls++;
    }
    if (this.state.froxelFog?.execute && targets.resolvedDepthView) {
      const env = this.host.getEnvironment?.();
      this.state.froxelFog.execute(enc, {
        prevViewProj: targets.prevViewProj,
        camPos: ctx.camera?.eye ?? ctx.camera?.pos ?? [0, 2, 0],
        sunDir: env?.sunDir,
        sunPower: env?.sunIntensity,
        sunColor: env?.sunColor,
        time: ctx.time,
        frameIndex: ctx.frameIndex,
      });
      calls++;
    }
    if (this.state.gi?.scheduleFrame) {
      this.state.gi.scheduleFrame();
      if (ctx.giRayBuffers && this.state.gi.update) {
        this.state.gi.update(enc, ctx.giRayBuffers);
        calls++;
      }
    }
    if (this.state.autoExposure?.execute && targets.colorView) {
      this.state.autoExposure.execute(enc, targets.colorView, targets.width, targets.height, ctx.dt);
      calls++;
    }
    return calls;
  }

  destroy() {
    try { this.state.pathTracer?.packedScene?.destroy?.(); } catch { /* gone */ }
    for (const k of Object.keys(this.state)) {
      try { this.state[k]?.destroy?.(); } catch { /* gone */ }
      this.state[k] = null;
    }
    try { this.preSkinSystem?.destroy?.(); } catch { /* gone */ }
    try { this.motionPass?.destroy?.(); } catch { /* gone */ }
    this.preSkinSystem = this.motionPass = null;
    this.needsHdr = false;
  }
}
