// @gelatin/engine/gpu/phase3-ext — Lazy-loaded Phase 1.5 / 3 / 4A Subsystem Orchestrator
// Zero bytes in the minimal 1-ball WebGPU bundle; dynamically imports each feature chunk ONLY when enabled!

const MOTION_VB_LAYOUT = /* @__PURE__ */ Object.freeze([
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
    arrayStride: 16, stepMode: 'vertex',
    attributes: [
      { shaderLocation: 4, offset: 0, format: 'unorm8x4' },
      { shaderLocation: 5, offset: 4, format: 'float32x2' },
      { shaderLocation: 6, offset: 12, format: 'snorm8x4' },
    ],
  },
]);

export class Phase3Extension {
  constructor(host) {
    this.host = host;
    this.needsHdr = false;
    this.state = {
      taau: null, xegtao: null, froxelFog: null, decals: null, areaLights: null,
      dof: null, reflectionProbes: null, style: null, gi: null,
      preSkin: null, autoExposure: null, pathTracer: null,
    };
    this.motionPass = null;
    this.preSkinSystem = null;
    this._areaLightList = [];
    this._taauMotionReq = false;
    this._preSkinMotionReq = false;
    this._prevInstanceBuf = null;
    this._prevInstanceBytes = 0;
    this.stats = { decals: 0, areaLights: 0, reflectionProbes: 0, xegtao: 0, froxelFog: 0, taau: 0, dof: 0, style: 0, autoExposure: 0, motion: 0 };
  }

  get hasPostEffects() {
    return Boolean(
      this.state.taau
      || this.state.froxelFog
      || this.state.dof?.enabled
      || this.state.style
      || this.state.autoExposure?.isEnabled?.(),
    );
  }

  get needsDepth() {
    return Boolean(
      this.motionPass
      || this.state.taau
      || this.state.xegtao
      || this.state.froxelFog
      || this.state.decals?.count
      || this.state.areaLights?.count
      || this.state.reflectionProbes?.pool?.count
      || this.state.dof?.enabled
      || this.state.style,
    );
  }

  get needsOpaqueColor() {
    return Boolean(
      this.state.areaLights?.count
      || this.state.reflectionProbes?.pool?.count
      || (this.state.xegtao && !this.state.xegtao.aoOnly),
    );
  }

  get autoExposureBuffer() {
    const ae = this.state.autoExposure;
    return ae && !ae.disposed && ae.isEnabled?.() ? ae.getExposureBuffer() : null;
  }

  get xegtaoView() {
    const xe = this.state.xegtao;
    return xe && !xe.disposed ? xe.outputView : null;
  }

  get froxelFogActive() {
    return Boolean(this.state.froxelFog && !this.state.froxelFog.disposed);
  }

  _updateNeedsHdr() {
    this.needsHdr = Boolean(
      this.motionPass
      || this.state.taau
      || this.state.xegtao
      || this.state.froxelFog
      || this.state.decals?.count
      || this.state.areaLights?.count
      || this.state.reflectionProbes?.pool?.count
      || this.state.dof?.enabled
      || this.state.style
      || this.state.autoExposure?.isEnabled?.(),
    );
  }

  _setMotionReq(slot, want) {
    const key = slot === 'taau' ? '_taauMotionReq' : '_preSkinMotionReq';
    if (this[key] === want) return;
    this[key] = want;
    this.host.requestMotionVectors(want);
  }

  async _syncMotionPass(device, targets) {
    const need = Boolean(this._taauMotionReq || this._preSkinMotionReq);
    if (!need) {
      if (this.motionPass) { try { this.motionPass.destroy?.(); } catch { /* gone */ } this.motionPass = null; }
      if (this._prevInstanceBuf) { try { this._prevInstanceBuf.destroy?.(); } catch { /* gone */ } this._prevInstanceBuf = null; this._prevInstanceBytes = 0; }
      return;
    }
    if (!this.motionPass && targets?.mainSceneBindGroupLayout) {
      const { MotionVectorPass } = await import('./pre-skin.mjs');
      if (this.host.getDevice() !== device) return;
      if (!this.motionPass && (this._taauMotionReq || this._preSkinMotionReq)) {
        this.motionPass = new MotionVectorPass(device, targets.mainSceneBindGroupLayout, MOTION_VB_LAYOUT);
      }
    }
  }

  resetHistory() {
    this.state.taau?.resetHistory?.();
    this.state.froxelFog?.resetHistory?.();
    this.state.autoExposure?.resetHistory?.();
  }

  resize(width, height) {
    let rebind = false;
    if (this.state.taau && !this.state.taau.disposed) this.state.taau.resize(width, height);
    if (this.state.xegtao && !this.state.xegtao.disposed) {
      const prev = this.state.xegtao.outputView;
      this.state.xegtao.resize(width, height);
      if (this.state.xegtao.outputView !== prev) rebind = true;
    }
    if (this.state.dof && !this.state.dof.disposed) this.state.dof.resize(width, height);
    if (this.state.style && !this.state.style.disposed) this.state.style.resize?.(width, height);
    if (rebind) this.host.onExtTargetsChanged?.(false);
  }

  async configure(name, arg) {
    const device = this.host.getDevice();
    if (!device) return null;
    const caps = this.host.getCaps();
    const targets = this.host.getTargets();

    if (name === 'taau') {
      this.state.taau?.destroy?.(); this.state.taau = null;
      if (!arg) {
        this._setMotionReq('taau', false);
        await this._syncMotionPass(device, targets);
        this._updateNeedsHdr();
        this.host.onExtTargetsChanged?.(false);
        return null;
      }
      const { TaauUpscaler } = await import('./taau.mjs');
      if (this.host.getDevice() !== device) return null;
      const opts = typeof arg === 'object' ? arg : { preset: typeof arg === 'string' ? arg : 'quality' };
      const mode = opts.mode ?? (caps.isMobileTbdr ? 'sgsr2' : 'taau');
      this.state.taau = new TaauUpscaler(device, { ...opts, mode, displayWidth: targets.width, displayHeight: targets.height });
      this._setMotionReq('taau', true);
      await this._syncMotionPass(device, targets);
      this._updateNeedsHdr();
      this.host.onExtTargetsChanged?.(true);
      return this.state.taau;
    }

    if (name === 'xegtao') {
      this.state.xegtao?.destroy?.(); this.state.xegtao = null;
      if (!arg) {
        this._updateNeedsHdr();
        this.host.onExtTargetsChanged?.(false);
        return null;
      }
      const { XeGtaoPass } = await import('./xegtao.mjs');
      if (this.host.getDevice() !== device) return null;
      const opts = typeof arg === 'object' ? arg : {};
      this.state.xegtao = new XeGtaoPass(device, { width: targets.width, height: targets.height, ...opts });
      this._updateNeedsHdr();
      this.host.onExtTargetsChanged?.(true);
      return this.state.xegtao;
    }

    if (name === 'froxelFog') {
      this.state.froxelFog?.destroy?.(); this.state.froxelFog = null;
      if (!arg) {
        this._updateNeedsHdr();
        this.host.onExtTargetsChanged?.(false);
        return null;
      }
      const { FroxelFogPass } = await import('./froxel-fog.mjs');
      if (this.host.getDevice() !== device) return null;
      const opts = typeof arg === 'object' ? arg : {};
      this.state.froxelFog = new FroxelFogPass(device, opts);
      this._updateNeedsHdr();
      this.host.onExtTargetsChanged?.(true);
      return this.state.froxelFog;
    }

    if (name === 'decals') {
      const list = Array.isArray(arg) ? arg : (Array.isArray(arg?.items) ? arg.items : []);
      if (!list.length) {
        this.state.decals?.destroy?.(); this.state.decals = null;
        this._updateNeedsHdr();
        this.host.onExtTargetsChanged?.(false);
        return null;
      }
      const { DecalManager } = await import('./ltc-decals.mjs');
      if (this.host.getDevice() !== device) return null;
      this.state.decals?.destroy?.();
      const mgr = new DecalManager();
      for (const d of list) mgr.addDecal({ ...d, position: d.position ?? d.pos ?? [0, 0, 0], rotation: d.rotation ?? d.rot ?? [0, 0, 0] });
      mgr.upload(device);
      this.state.decals = mgr;
      this._updateNeedsHdr();
      this.host.onExtTargetsChanged?.(true);
      return mgr;
    }

    if (name === 'areaLights') {
      this._areaLightList = Array.isArray(arg) ? arg : (Array.isArray(arg?.items) ? arg.items : []);
      if (!this._areaLightList.length) {
        this.state.areaLights?.destroy?.(); this.state.areaLights = null;
        this._updateNeedsHdr();
        this.host.onExtTargetsChanged?.(false);
        return null;
      }
      const { LtcAreaLightManager } = await import('./ltc-decals.mjs');
      if (this.host.getDevice() !== device) return null;
      if (this.state.areaLights && !this.state.areaLights.disposed) {
        this.state.areaLights.setLights(this._areaLightList);
      } else {
        this.state.areaLights = new LtcAreaLightManager(device, this._areaLightList);
      }
      this._updateNeedsHdr();
      this.host.onExtTargetsChanged?.(true);
      return { lut: this.state.areaLights.lut, lights: this.state.areaLights.lights, manager: this.state.areaLights };
    }

    if (name === 'dof') {
      this.state.dof?.destroy?.(); this.state.dof = null;
      if (!arg || (typeof arg === 'object' && arg.enabled === false)) {
        this._updateNeedsHdr();
        this.host.onExtTargetsChanged?.(false);
        return null;
      }
      const { BokehDofPass } = await import('./ltc-decals.mjs');
      if (this.host.getDevice() !== device) return null;
      const opts = typeof arg === 'object' ? arg : {};
      this.state.dof = new BokehDofPass(device, { enabled: true, width: targets.width, height: targets.height, ...opts });
      this._updateNeedsHdr();
      this.host.onExtTargetsChanged?.(true);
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
      if (!arg || (typeof arg === 'object' && arg.enabled === false)) {
        this._updateNeedsHdr();
        this.host.onExtTargetsChanged?.(false);
        return null;
      }
      const { AutoExposurePass } = await import('./ltc-decals.mjs');
      if (this.host.getDevice() !== device) return null;
      const opts = typeof arg === 'object' ? { enabled: true, ...arg } : { enabled: true };
      this.state.autoExposure = new AutoExposurePass(device, opts);
      this._updateNeedsHdr();
      this.host.onExtTargetsChanged?.(true);
      return this.state.autoExposure;
    }

    if (name === 'reflectionProbes') {
      const list = Array.isArray(arg) ? arg : (Array.isArray(arg?.items) ? arg.items : []);
      if (!list.length) {
        this.state.reflectionProbes?.destroy?.();
        this.state.reflectionProbes = null;
        this._updateNeedsHdr();
        this.host.onExtTargetsChanged?.(false);
        return null;
      }
      const [{ LocalProbePool, LocalProbeCompositePass }, { bakeReflectionProbesOp }] = await Promise.all([
        import('./ssr-probes.mjs'),
        import('./cubemap-probes.mjs'),
      ]);
      if (this.host.getDevice() !== device) return null;
      this.state.reflectionProbes?.destroy?.();
      const pool = new LocalProbePool({ maxProbes: Math.max(64, list.length) });
      const descs = new Map();
      list.forEach((p, idx) => {
        const id = String(p.id ?? `probe_${idx}`);
        pool.addProbe({
          id,
          center: p.center ?? [0, 0, 0],
          boxMin: p.boxMin ?? [-5, -5, -5],
          boxMax: p.boxMax ?? [5, 5, 5],
          priority: p.priority ?? 0,
          blendDistance: p.blendDistance ?? 1.0,
          layerIndex: idx,
          intensity: p.intensity ?? 1.0,
        });
        descs.set(id, { ...p, id });
      });
      const pass = new LocalProbeCompositePass(device, typeof arg === 'object' && !Array.isArray(arg) ? arg : {});
      pass.ensureAtlas(list.length);
      pool.upload(device);
      const state = {
        pool,
        pass,
        descs,
        get count() { return pool.count; },
        get probes() { return pool.probes; },
        listProbes: () => pool.listProbes(),
        selectProbes: (pos, maxCount) => pool.selectProbes(pos, maxCount),
        destroy() { pool.destroy(); pass.destroy(); descs.clear(); },
      };
      this.state.reflectionProbes = state;
      const renderer = this.host.getRenderer?.();
      if (renderer?.initialized && !renderer.disposed && !renderer.deviceLost) {
        await bakeReflectionProbesOp(renderer, state, null);
      }
      this._updateNeedsHdr();
      this.host.onExtTargetsChanged?.(true);
      this.host.onNeedsFrame();
      return state;
    }

    if (name === 'style') {
      const mode = typeof arg === 'string' ? arg : arg?.mode;
      if (!mode || mode === 'pbr') {
        this.state.style?.destroy?.(); this.state.style = null;
        this._updateNeedsHdr();
        this.host.onExtTargetsChanged?.(false);
        return null;
      }
      const mod = await import('./style-toon.mjs');
      if (this.host.getDevice() !== device) return null;
      this.state.style?.destroy?.();
      const opts = typeof arg === 'object' ? arg : { mode };
      this.state.style = mod.StylizedOutlinePass
        ? new mod.StylizedOutlinePass(device, { width: targets.width, height: targets.height, ...opts })
        : { mode, opts };
      this._updateNeedsHdr();
      this.host.onExtTargetsChanged?.(true);
      return this.state.style;
    }

    if (name === 'gi') {
      this.state.gi?.destroy?.(); this.state.gi = null;
      if (!arg) return null;
      const { createDdgiSystem } = await import('./gi-probes.mjs');
      if (this.host.getDevice() !== device) return null;
      const src = arg?.volumes ?? this.host.getScene() ?? [];
      this.state.gi = createDdgiSystem(device, src, typeof arg === 'object' ? arg : {});
      this.host.onNeedsFrame();
      return this.state.gi;
    }

    if (name === 'preSkin') {
      this.preSkinSystem?.destroy?.(); this.preSkinSystem = null;
      if (!arg) {
        this._setMotionReq('preSkin', false);
        await this._syncMotionPass(device, targets);
        this._updateNeedsHdr();
        this.host.onExtTargetsChanged?.(false);
        return null;
      }
      const { PreSkinSystem } = await import('./pre-skin.mjs');
      if (this.host.getDevice() !== device) return null;
      this.preSkinSystem = new PreSkinSystem(device);
      this._setMotionReq('preSkin', true);
      await this._syncMotionPass(device, targets);
      this._updateNeedsHdr();
      this.host.onExtTargetsChanged?.(true);
      return { preSkinSystem: this.preSkinSystem, motionPass: this.motionPass };
    }

    if (name === 'pathTrace') {
      const { camera, opts = {} } = arg ?? {};
      const [{ sceneToBuffers }, { BoundedPathTracer }] = await Promise.all([import('./scene-buffers.mjs'), import('./pathtrace.mjs')]);
      if (this.host.getDevice() !== device) return null;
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
      prevInstanceBuf: renderer?._preSkin?.prevInstanceBuf ?? this.preSkinSystem?.prevInstanceBuf ?? this._prevInstanceBuf ?? null,
      world,
      time: ctx.time,
      jitterX: renderer?._taauJitter?.ndcX ?? 0,
      jitterY: renderer?._taauJitter?.ndcY ?? 0,
      renderer,
    };
  }

  snapshotInstanceHistory(enc, world) {
    if (!this.motionPass || !world?.instances?.buffer || !this.host.getDevice()) return;
    const src = world.instances.buffer;
    if (!src.size) return;
    if (!this._prevInstanceBuf || this._prevInstanceBytes < src.size) {
      try { this._prevInstanceBuf?.destroy(); } catch { /* gone */ }
      this._prevInstanceBytes = src.size;
      this._prevInstanceBuf = this.host.getDevice().createBuffer({
        label: 'ext-prev-instances',
        size: src.size,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
    }
    enc.copyBufferToBuffer(src, 0, this._prevInstanceBuf, 0, src.size);
  }

  /** Post-opaque live overlays: projected OBB decals & Heitz LTC area lights onto rt.hv. */
  encodePostOpaque(enc, r, { depthView, opaqueView, targetView, width, height, drsW, drsH }) {
    let calls = 0;
    const d = this.host.getDevice();
    if (!d || !depthView || !targetView) return 0;
    if (this.state.decals?.count) {
      const n = this.state.decals.encodeOverlay(enc, d, { frameBuf: r._frameBuffer, depthView, targetView, width, height, drsW, drsH });
      if (n > 0) { calls += n; this.stats.decals++; }
    }
    if (this.state.areaLights?.count && opaqueView) {
      const n = this.state.areaLights.encode(enc, { frameBuf: r._frameBuffer, depthView, opaqueView, targetView, width, height, drsW, drsH, rteOrigin: r._rteOrigin });
      if (n > 0) { calls += n; this.stats.areaLights++; }
    }
    if (this.state.reflectionProbes?.pool?.count && opaqueView) {
      const n = this.state.reflectionProbes.pass.encode(enc, {
        frameBuf: r._frameBuffer,
        depthView,
        opaqueView,
        targetView,
        probePool: this.state.reflectionProbes.pool,
        width,
        height,
        drsW,
        drsH,
        rteOrigin: r._rteOrigin,
      });
      if (n > 0) { calls += n; this.stats.reflectionProbes++; }
    }
    return calls;
  }

  /** XeGTAO / SSILVB replacement for standard SSAO. Returns pass count (> 0 when XeGTAO ran). */
  encodeAo(enc, r, { depthView, colorView, width, height }) {
    const xe = this.state.xegtao;
    if (!xe || xe.disposed || !depthView || !colorView) return 0;
    if (xe.width !== width || xe.height !== height) {
      xe.resize(width, height);
      this.host.onExtTargetsChanged?.(false);
    }
    const fovY = r._camera?.fovY ?? r._camera?.fov ?? (48 * Math.PI) / 180;
    const radFov = fovY > 3.2 ? (fovY * Math.PI) / 180 : fovY;
    xe.execute(enc, {
      depthView,
      colorView,
      near: r._fF[55] || 0.1,
      far: r._fF[59] || 1000.0,
      fovY: radFov,
      frameIndex: r._frame,
    });
    this.stats.xegtao++;
    return xe.aoOnly ? 3 : 2;
  }

  /** Live post-processing chain (FroxelFog apply, TAAU upscale/sharpen, Bokeh DoF, Stylized JFA Outlines, Auto-Exposure). */
  encodePostProcess(enc, r, { ctx, eye, depthView, motionView, width, height, drsW, drsH }) {
    let calls = 0;
    const rt = r._rt;
    if (!rt.h || !rt.hv) return 0;
    const near = r._fF[55] || 0.1;
    const far = r._fF[59] || 1000.0;
    const env = r._settings.environment;

    if (this.state.froxelFog && !this.state.froxelFog.disposed && depthView) {
      this.state.froxelFog.execute(enc, {
        invViewProj: r._invViewProj,
        prevViewProj: r._prevViewProj ?? r._steadyViewProj,
        camPos: eye,
        sunDir: env.sunDir,
        sunPower: env.sunIntensity,
        sunColor: env.sunColor,
        ambientColor: env.skyHorizon,
        fogColor: env.fogColor ?? env.skyHorizon,
        near,
        time: ctx.time,
        frameIndex: ctx.frameIndex,
        reset: r._taaReset,
      });
      calls++;
      calls += this.state.froxelFog.executeApply(enc, {
        targetView: rt.hv,
        depthView,
        width,
        height,
        drsW,
        drsH,
        near,
        far,
      });
      this.stats.froxelFog++;
    }

    if (this.state.taau && !this.state.taau.disposed && depthView) {
      const tu = this.state.taau;
      if (tu.displayWidth !== width || tu.displayHeight !== height) tu.resize(width, height);
      const res = tu.execute(enc, {
        colorView: rt.hv,
        depthView,
        motionView: motionView ?? null,
        renderWidth: drsW,
        renderHeight: drsH,
        frameIndex: r._frame,
        near,
        far,
        reset: r._taaReset,
      });
      if (res?.outputTex) enc.copyTextureToTexture({ texture: res.outputTex }, { texture: rt.h }, [width, height, 1]);
      r._taaReset = false;
      calls += 2;
      this.stats.taau++;
    }

    if (this.state.dof && !this.state.dof.disposed && this.state.dof.enabled && depthView) {
      const dof = this.state.dof;
      if (dof.width !== width || dof.height !== height) dof.resize(width, height);
      dof.execute(enc, { colorView: rt.hv, depthView, near, far });
      calls += 1 + dof.executeComposite(enc, { targetView: rt.hv, width, height, drsW, drsH });
      this.stats.dof++;
    }

    if (this.state.style && !this.state.style.disposed && this.state.style.execute && depthView) {
      const st = this.state.style;
      if (st.width !== width || st.height !== height) st.resize?.(width, height);
      const res = st.execute(enc, { colorView: rt.hv, depthView, near, far });
      if (res?.outputTex) enc.copyTextureToTexture({ texture: res.outputTex }, { texture: rt.h }, [width, height, 1]);
      calls += 2;
      this.stats.style++;
    }

    if (this.state.gi?.scheduleFrame) {
      this.state.gi.scheduleFrame();
      if (ctx.giRayBuffers && this.state.gi.update) {
        this.state.gi.update(enc, ctx.giRayBuffers);
        calls++;
      }
    }

    if (this.state.autoExposure && !this.state.autoExposure.disposed && this.state.autoExposure.isEnabled?.()) {
      this.state.autoExposure.execute(enc, rt.hv, drsW, drsH, ctx.dt);
      calls++;
      this.stats.autoExposure++;
    }

    return calls;
  }

  /** Backward-compatible standalone encode hook. */
  encode(enc, ctx) {
    let calls = 0;
    const targets = this.host.getTargets();
    if (this.state.froxelFog?.execute && targets.resolvedDepthView) {
      const env = this.host.getEnvironment?.();
      this.state.froxelFog.execute(enc, {
        invViewProj: ctx.invViewProj,
        prevViewProj: targets.prevViewProj,
        camPos: ctx.camera?.eye ?? ctx.camera?.pos ?? [0, 2, 0],
        sunDir: env?.sunDir,
        sunPower: env?.sunIntensity,
        sunColor: env?.sunColor,
        ambientColor: env?.skyHorizon,
        fogColor: env?.fogColor ?? env?.skyHorizon,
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
    this._setMotionReq('taau', false);
    this._setMotionReq('preSkin', false);
    try { this.state.pathTracer?.packedScene?.destroy?.(); } catch { /* gone */ }
    for (const k of Object.keys(this.state)) {
      try { this.state[k]?.destroy?.(); } catch { /* gone */ }
      this.state[k] = null;
    }
    try { this.preSkinSystem?.destroy?.(); } catch { /* gone */ }
    try { this.motionPass?.destroy?.(); } catch { /* gone */ }
    try { this._prevInstanceBuf?.destroy?.(); } catch { /* gone */ }
    this.preSkinSystem = this.motionPass = this._prevInstanceBuf = null;
    this._prevInstanceBytes = 0;
    this.needsHdr = false;
  }
}
