// @gelatin/engine/gpu/renderer-ops — Lazy-loaded async GPU operations (picking, scatter readback, GPU benchmark, exponential-backoff TDR recovery, ocean/HDRI setup)

const DEFAULT_BACKOFF_MS = [200, 600, 1500];

function sleepBackoff(r, ms) {
  if (!(ms > 0)) return Promise.resolve();
  return new Promise((resolve) => {
    const done = () => { r._backoffTimer = null; resolve(); };
    r._backoffTimer = { cancel: () => { clearTimeout(id); done(); } };
    const id = setTimeout(done, ms);
  });
}

export async function runRecover(r, kinds) {
  const backoff = r.opts.recoveryBackoffMs;
  const delays = Array.isArray(backoff) && backoff.length ? backoff : DEFAULT_BACKOFF_MS;
  let lastError = null;
  for (let attempt = 0; attempt < delays.length && r.deviceLost && !r.disposed; attempt++) {
    await sleepBackoff(r, delays[attempt]);
    if (r.disposed || !r.deviceLost) return;
    try {
      r.opts.gpu = null; r.deviceLost = false;
      const savedScene = r._pendingScene ?? r._world?.scene ?? { objects: [] };
      r._pendingScene = null;
      await r._boot();
      r._world = r._makeWorld(savedScene);
      r._world.traits |= r._computeSceneTraits(r._world);
      r._pipes.traits = r._world.traits;
      r._pipes.simpleFlags = r._computeSimpleFlags(r._world);
      const loading = r._sync(), hdri = r._loadHdri();
      for (const kind of kinds) for (const { desc } of [...r._passes[kind].values()]) r._addPass(kind, desc);
      await Promise.all([loading, hdri, r._loaded()]);
      if (r.deviceLost || r.disposed) continue;
      r.initialized = true;
      if (r._pendingScene) { const late = r._pendingScene; r._pendingScene = null; await r.setScene(late); }
      r.opts.onDeviceRestored?.({ device: r.device, lostCount: r._lostCount, invalidateTextures: true });
      if (r._camera) r.render(r._camera, r._time, { force: true });
      return;
    } catch (e) {
      if (r.disposed) { r._free(); return; }
      lastError = e;
      r.deviceLost = true;
      console.error(`[Gelatin4] WebGPU device recovery attempt ${attempt + 1}/${delays.length} failed:`, e);
    }
  }
  if (r.deviceLost && !r.disposed) {
    r.opts.onDeviceLostPermanent?.(lastError ?? new Error('WebGPU device recovery exhausted'));
  }
}

export async function runReadScatter(r, world) {
  if (!world?.scatter?.length || r._readingBack || !r.device || r.deviceLost) return;
  r._readingBack = true;
  try {
    const enc = r.device.createCommandEncoder();
    for (const c of world.scatter) enc.copyBufferToBuffer(c.draw, 0, c.readback, 0, 20);
    r.device.queue.submit([enc.finish()]);
    let culled = 0;
    await Promise.all(world.scatter.map(async (s) => {
      try { await s.readback.mapAsync(GPUMapMode.READ); } catch { return; /* scene replaced or device lost */ }
      s.visible = new Uint32Array(s.readback.getMappedRange(0, 20))[1]; s.readback.unmap(); culled += Math.max(0, s.count - s.visible);
    }));
    if (world === r._world) r._counts.culledInstances = culled;
  } finally { r._readingBack = false; }
}

export async function runPick(r, x, y) {
  if (r._blocked()) return r._miss(x, y, r._blocked());
  r._sync();
  await r._pipes.start([...new Set([...r._world.lists.pick.map((it) => it.pipe), ...r._world.scatter.map((s) => s.pick)])]);
  if (r._blocked()) return r._miss(x, y, r._blocked());
  r._sync();
  if (!r._rt.pk) {
    r._target('pk', r.width, r.height, 'r32uint', GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC);
    r._target('pd', r.width, r.height, 'depth32float', GPUTextureUsage.RENDER_ATTACHMENT);
  }
  const d = r.device, rt = r._rt, w = r._world, buffer = r._pickBuffer, bg = r._bg, passes = r._working('pick');
  const enc = d.createCommandEncoder();
  const p = enc.beginRenderPass({
    colorAttachments: [{ view: rt.pkv, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }],
    depthStencilAttachment: { view: rt.pdv, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' },
  });
  p.setBindGroup(0, bg.pk);
  r._draw(p, w.lists.pick);
  r._drawScatter(p, (s) => s.pick, (s) => { p.setBindGroup(1, s.drawGroup); p.drawIndexedIndirect(s.draw, 0); });
  for (const c of passes) {
    if (c.pipeline) {
      p.setPipeline(c.pipeline);
      if (c.includeMainSceneBindGroup) p.setBindGroup(0, bg.mainScene); else if (c.includeFrameBindGroup) p.setBindGroup(0, bg.frameOnly);
    }
    c.draw?.(p, {
      device: d, queue: d.queue, encoder: enc, renderer: r, width: r.width, height: r.height, camera: r._camera, frustumPlanes: r._frustum,
      frameBindGroup: bg.frameOnly, mainSceneBindGroup: bg.mainScene, pickColorFormat: 'r32uint', pickDepthFormat: 'depth32float', pipeline: c.pipeline, resources: c.resources,
    });
  }
  p.end();
  enc.copyTextureToBuffer({ texture: rt.pk, origin: [x, y, 0] }, { buffer, bytesPerRow: 256 }, [1, 1, 1]);
  d.queue.submit([enc.finish()]);
  try { await buffer.mapAsync(GPUMapMode.READ); } catch { return r._miss(x, y, r._blocked() ?? 'the graphics card is lost'); }
  const pickId = new Uint32Array(buffer.getMappedRange(0, 4))[0];
  buffer.unmap();
  if (!pickId) return r._miss(x, y);
  let found = w.picked(pickId);
  for (const c of passes) found ??= c.resolvePick?.(pickId) ?? null;
  return r._hit(x, y, pickId, found);
}

export async function runBenchmark(r, frames, camera) {
  const n = Math.max(1, Number(frames) | 0);
  if (!r.initialized) return { frames: 0, totalMs: 0, wallMsPerFrame: 0, uncappedFps: 0 };
  const cam = camera ?? r._camera ?? { eye: [0, 3, 10], target: [0, 0, 0] }, t = r._time, q = r.device.queue;
  r._benchmarking = true;
  try {
    r.render(cam, t); r.render(cam, t + 1 / 60); await q.onSubmittedWorkDone();
    const start = performance.now();
    for (let k = 0; k < n; k++) r.render(cam, t + (k + 2) / 60);
    await q.onSubmittedWorkDone();
    const ms = Math.max(0.001, performance.now() - start);
    return { frames: n, totalMs: Number(ms.toFixed(2)), wallMsPerFrame: Number((ms / n).toFixed(3)), uncappedFps: Number(((1000 * n) / ms).toFixed(1)) };
  } finally { r._benchmarking = false; r._inFlight = 0; }
}

export function getOceanDebugViewsOp(r) {
  const sim = r._oceanIfft;
  if (!sim || sim.disposed) return null;
  return {
    displacementView: sim.dispView,
    slopeView: sim.slopeView,
    foamView: sim.foamView,
    causticView: sim.causticView,
    shoreView: r._shoreMap?.view ?? r._oceanFallback?.shoreView ?? null,
    size: sim.size,
    cascades: sim.cascades,
    cascadeLengths: [...sim.cascadeLengths],
    sampleSpectrumPreview: (outRgba, res, time, cascade) => sim.sampleSpectrumPreview(outRgba, res, time, cascade),
  };
}

export async function runSetOceanIfft(r, opts, loadHdrFrame) {
  if (r.disposed) return null;
  const turn = ++r._oceanReq;
  if (!opts) {
    if (r._oceanIfft) { r._oceanIfft.destroy(); r._oceanIfft = null; r._bind(); r.opts.onNeedsFrame?.(); }
    return null;
  }
  if (!r.device || r.deviceLost) return null;
  const dev = r.device, cfg = typeof opts === 'object' ? opts : {};
  const mod = r._oceanMod ?? (r._oceanMod = await import('./ocean-ifft.mjs'));
  if (r.disposed || r.deviceLost || r.device !== dev || turn !== r._oceanReq) return null;
  const reqSize = cfg.size ?? cfg.resolution, reqCasc = cfg.cascades;
  const canReuse = r._oceanIfft && !r._oceanIfft.disposed
    && (reqSize == null || (1 << Math.max(5, Math.min(8, Math.round(Math.log2(reqSize))))) === r._oceanIfft.size)
    && (reqCasc == null || Math.max(1, Math.min(3, Math.round(reqCasc))) === r._oceanIfft.cascades);
  if (canReuse) r._oceanIfft.configure(cfg);
  else {
    r._oceanIfft?.destroy();
    const sim = new mod.OceanIfftSimulation(dev, cfg);
    if (r._shoreMap) sim.setShoreInfo(r._shoreMap);
    r._oceanIfft = sim;
  }
  await loadHdrFrame();
  if (r.disposed || r.deviceLost || r.device !== dev || turn !== r._oceanReq) return null;
  r._oceanDebugFn = () => getOceanDebugViewsOp(r);
  r._ensureOptionalTargets(true);
  r._bind();
  r.opts.onNeedsFrame?.();
  return r._oceanIfft;
}

export async function runBakeShore(r, source, opts = {}) {
  if (r.disposed || !r.device || r.deviceLost) return null;
  if (!source) {
    r._shoreMap?.destroy(); r._shoreMap = null; r._oceanIfft?.setShoreInfo(null);
    r._bind(); r.opts.onNeedsFrame?.();
    return null;
  }
  const dev = r.device;
  const mod = r._oceanMod ?? (r._oceanMod = await import('./ocean-ifft.mjs'));
  if (r.disposed || r.deviceLost || r.device !== dev) return null;
  const baked = mod.uploadShoreBathymetry(dev, source, { waterLevel: r._settings.environment.waterLevel, ...opts });
  r._shoreMap?.destroy(); r._shoreMap = baked; r._oceanIfft?.setShoreInfo(baked);
  r._bind(); r.opts.onNeedsFrame?.();
  return { texture: baked.texture, view: baked.view, extent: baked.extent, resolution: baked.resolution, center: baked.center };
}

export async function runLoadHdri(r, source, turn, device, hdriTraitBit) {
  try {
    const { createHdriEnvironment } = await import('./hdri.mjs');
    const made = await createHdriEnvironment(device, source, { keepBg: true, ...r._hdriOptions });
    if (r.disposed || turn !== r._hdriLoad || device !== r.device) { made?.destroy(); return null; }
    r._hdri?.destroy(); r._hdri = made; r._taaReset = true; r._bind();
    if (made?.isActive && r._world && r._pipes) {
      r._world.traits |= hdriTraitBit;
      if (r._pipes.traits !== r._world.traits) { r._pipes.traits = r._world.traits; r._invalidateBundles(); }
      const active = r._activeTrimPipes();
      if (active.length) await r._pipes.ensureTrimmed(active, r._world.traits);
    }
    return made;
  } catch (e) {
    console.error('[Gelatin4] HDRI load failed:', e);
    r._textures?.errors.push({ materialId: '', slot: 'hdri', url: typeof source === 'string' ? source : null, error: `HDRI load failed: ${e.message}` });
    return null;
  }
}

export async function openGpuDevice(r, r1Features) {
  const given = r.opts.gpu ? await r.opts.gpu : null;
  if (given?.adapter && given?.device) {
    r.adapter = given.adapter; r.device = given.device; r._ownsDevice = Boolean(given.ownsDevice);
    r._enabledFeatures = r1Features.filter((f) => r.device.features?.has?.(f));
    return;
  }
  if (given?.adapter) r.adapter = given.adapter;
  else {
    const windows = navigator.userAgentData?.platform === 'Windows' || /Win/i.test(navigator.userAgent || '');
    r.adapter = (await navigator.gpu.requestAdapter(windows ? undefined : { powerPreference: r.opts.powerPreference ?? 'high-performance' }))
      ?? (windows ? null : await navigator.gpu.requestAdapter());
  }
  if (!r.adapter) throw new Error('No WebGPU adapter');
  const has = r.adapter.limits ?? {}, requiredLimits = {};
  for (const [name, standard, most] of [['maxTextureArrayLayers', 256, 2048], ['maxTextureDimension2D', 8192, 8192], ['maxStorageBufferBindingSize', 134217728, 1073741824], ['maxBufferSize', 268435456, 2147483648]]) {
    if (has[name] > standard && most > standard) requiredLimits[name] = Math.min(most, has[name]);
  }
  const requiredFeatures = r.opts.forceBaseline ? [] : r1Features.filter((f) => r.adapter.features?.has?.(f));
  const desc = {};
  if (Object.keys(requiredLimits).length) desc.requiredLimits = requiredLimits;
  if (requiredFeatures.length) desc.requiredFeatures = requiredFeatures;
  r.device = await r.adapter.requestDevice(desc);
  r._enabledFeatures = requiredFeatures.filter((f) => r.device.features?.has?.(f));
  r._ownsDevice = true;
}

export async function runWhenLoaded(r) {
  if (!r._world || !r._pipes || r.deviceLost) return;
  for (let pass = 0; pass < 4; pass++) {
    const t0 = r._textures;
    await r._sync();
    if (r.disposed || r.deviceLost) return;
    await t0.ready;
    if (r.disposed || r.deviceLost) return;
    if (r._textures !== t0 || r._world.texturesDirty || r._world.waits.size) continue;
    break;
  }
  if (r.disposed || r.deviceLost || !r._world || !r._pipes) return;
  await r._hdrReady;
  if (r.disposed || r.deviceLost || !r._world || !r._pipes) return;
  r._world.traits |= r._computeSceneTraits(r._world);
  if (r._pipes.traits !== r._world.traits) {
    r._pipes.traits = r._world.traits;
    r._invalidateBundles();
    const active = r._activeTrimPipes();
    if (active.length) await r._pipes.ensureTrimmed(active, r._world.traits);
  }
  if (r._wantHdr()) {
    const hdrTrim = r._activeTrimPipes(true);
    if (hdrTrim.length) await r._pipes.ensureTrimmed(hdrTrim, r._world.traits);
  }
  await r._pipes.idle();
  if (!r.disposed && !r.deviceLost) r._sync();
}

const EXT_LABELS = {
  taau: 'setTAAU()', xegtao: 'setXeGTAO()', froxelFog: 'setFroxelFog()', decals: 'setDecals() / scene.addDecal()',
  areaLights: 'setAreaLights() / scene.addAreaLight()', dof: 'setDoF()', reflectionProbes: 'setReflectionProbes()',
  style: 'setStyle() / scene.setStyle()', gi: 'setGI() / scene.addGiVolume()', preSkin: 'setPreSkin()', autoExposure: 'autoExposure',
};

export function applyInitOptions(r) {
  if (r.disposed) return;
  const o = r.opts;
  for (const [opt, fn] of [
    ['taau', 'setTAAU'], ['xegtao', 'setXeGTAO'], ['froxelFog', 'setFroxelFog'],
    ['decals', 'setDecals'], ['areaLights', 'setAreaLights'], ['dof', 'setDoF'], ['reflectionProbes', 'setReflectionProbes'],
    ['preSkin', 'setPreSkin'], ['oceanIfft', 'setOceanIfft'], ['rvt', 'setRvt'],
  ]) if (o[opt]) r[fn](o[opt]);
  if (o.gi && o.gi !== 'off') r.setGI(o.gi);
  if (o.shadows === 'vsm' || (o.shadows && typeof o.shadows === 'object')) r.setVsm(o.shadows === 'vsm' ? true : o.shadows);
  if (o.atmosphere === 'planet' || (typeof o.atmosphere === 'object' && o.atmosphere)) r.setPlanetAtmosphere(o.atmosphere);
  const st = typeof o.style === 'string' ? o.style : o.style?.mode;
  if (st && st !== 'pbr') r.setStyle(o.style);
  if (o.cameraExposure) r._extOp('cameraExposure', o.cameraExposure);
  if (o.autoExposure) r._deferredExt('autoExposure', o.autoExposure);
}

export async function runDeferredExt(r, name, arg, warnOnceFn) {
  if (r.disposed) return null;
  const active = Array.isArray(arg)
    ? arg.length > 0
    : (name === 'style' ? Boolean(arg && (typeof arg === 'string' ? arg !== 'pbr' : arg.mode && arg.mode !== 'pbr')) : Boolean(arg));
  if (!active) return r._ext ? r._ext.configure(name, arg) : null;
  if (!(arg && typeof arg === 'object' && !Array.isArray(arg) && (arg.preview || arg.instantiatePreview))) {
    warnOnceFn(`${EXT_LABELS[name] ?? name} is a preview/standalone module scheduled for live forward/post shader wiring in v1.2+ (no live render pass or GPU allocation is activated in v1.1).`);
    return null;
  }
  return runExtOp(r, name, arg);
}

export function loadSkyBakerOp(r) {
  const d = r.device;
  return import('./sky-baker.mjs').then(({ DynamicSkyBaker }) => {
    if (r.disposed || r.device !== d) return;
    r._skyBaker = r._registerCache(new DynamicSkyBaker(d, r._frameBuffer));
    r._bind();
    r.opts.onNeedsFrame?.();
  }).catch((e) => { console.warn('[Gelatin4] Dynamic sky baker unavailable:', e?.message ?? e); });
}

export function loadCullerOp(r) {
  const d = r.device;
  return import('./cull-instances.mjs').then(({ InstanceCuller }) => {
    if (r.disposed || r.device !== d || !r._pipes) return;
    r._culler = r._registerCache(new InstanceCuller(d, r._pipes.layouts.mainScene, r._pipes.layouts.sc, r._settings.msaa, r.swapFormat, () => {
      r._invalidateBundles();
      r.opts.onNeedsFrame?.();
    }));
    if (r._world) r._world.cullDirty = true;
    r.opts.onNeedsFrame?.();
  }).catch((e) => { console.warn('[Gelatin4] Instance culler unavailable:', e?.message ?? e); });
}

export function loadRibbonsOp(r) {
  const d = r.device;
  return import('./ribbon-lines.mjs').then(({ RibbonLineDrawer }) => {
    if (r.disposed || r.device !== d || !r._pipes) return;
    r._ribbons = r._registerCache(new RibbonLineDrawer(d, r._pipes.layouts.mainScene, r._settings.msaa, r.swapFormat));
    r._invalidateBundles();
    r.opts.onNeedsFrame?.();
  }).catch((e) => { console.warn('[Gelatin4] Ribbon line drawer unavailable:', e?.message ?? e); });
}

export async function runExtOp(r, name, arg) {
  if (r.disposed) return null;
  r._extLoading ??= import('./phase3-ext.mjs').then(({ Phase3Extension }) => {
    if (r.disposed) return null;
    r._ext = r._registerCache(new Phase3Extension({
      getDevice: () => r.device,
      getCaps: () => r.capabilities(),
      getTargets: () => r.getFrameGraphTargets(),
      getScene: () => r._world?.scene ?? null,
      getWorld: () => r._world,
      getEnvironment: () => r._settings.environment,
      setExposure: (ev) => r.setEnvironment({ exposure: ev }),
      requestMotionVectors: (en) => r.requestMotionVectors(en),
      onNeedsFrame: () => r.opts.onNeedsFrame?.(),
    }));
    return r._ext;
  });
  const ext = await r._extLoading;
  return ext?.configure(name, arg) ?? null;
}

export async function upgradeStubBaker(r, device, stub, refs) {
  const { bakeProceduralMaterialArrays } = await import('./pbr-baker.mjs');
  if (r.disposed || r.device !== device) return;
  const real = await bakeProceduralMaterialArrays(device, r.opts.extraFieldMaterials ?? [], { size: r.opts.pbrTexSize, layers: refs ?? [] });
  if (r.disposed || r.device !== device) { real.destroy(); return; }
  const oldExt = stub._extCtx;
  Object.assign(stub, real, { isStub: false });
  if (oldExt && !stub._extCtx) stub._extCtx = oldExt;
  r._bind();
  r.opts.onNeedsFrame?.();
}

export async function upgradeStubTextures(r, device, baker, stub, pending, needsReal) {
  const { MaterialTextures } = await import('./material-textures.mjs');
  if (r.disposed || r.device !== device) return;
  const real = new MaterialTextures(device, baker, {
    lazyBase: true,
    onReady: () => { if (r._world) { r._world.texturesDirty = true; r._sync(); } r._invalidateBundles(); r.opts.onNeedsFrame?.(); },
  });
  if (stub.errors.length) real.errors.push(...stub.errors);
  r._textures = real;
  if (r._world) r._world.textures = real;
  const seen = new Set();
  for (const [m, sc, again] of pending) { real.attach(m, sc, again); seen.add(m); }
  if (r._world) {
    for (const m of r._world.bySource.values()) if (!seen.has(m) && needsReal(m)) real.attach(m, r._world.scene, false);
    r._world.texturesDirty = true;
    r._sync();
  }
  r.opts.onNeedsFrame?.();
}
