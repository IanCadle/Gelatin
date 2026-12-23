// @gelatin/engine/gpu/phase3-ext — Lazy-loaded Phase 1.5 / 3 / 4A Subsystem Orchestrator
// Zero bytes in the minimal 1-ball WebGPU bundle; dynamically imports each feature chunk ONLY when enabled!

import { normalizeStyle, parseColorLinear, warnOnce } from '../core/index.mjs';

const UNIMPLEMENTED_STYLE_KEYS = Object.freeze([
  'rimStrength', 'rimPower', 'rimColor', 'shadowTint', 'flattenedGi',
  'flatNormals', 'faceShadowMap', 'ramp', 'specularSize', 'specularSmoothness', 'specularStrength',
]);

/** Normalize a Gelatin camera for BoundedPathTracer (matches writeFrameOp: fovY ?? fov degrees->rad, target ?? lookAt, view matrix). */
export function normalizePathTraceCamera(camera) {
  if (!camera || typeof camera !== 'object') return { eye: [0, 1.5, 4], target: [0, 0, 0], up: [0, 1, 0], fov: (48 * Math.PI) / 180, near: 0.05, far: 1000 };
  let eye = camera.eye ?? camera.pos ?? camera.position ?? null;
  let target = camera.target ?? camera.lookAt ?? null;
  let up = camera.up ?? null;
  if (camera.view && camera.view.length >= 16 && (!eye || !target)) {
    // Column-major rigid view matrix V = [R | t]: camera axes are rows of R, world eye = -R^T * t.
    const v = camera.view;
    const rx = v[0], ry = v[4], rz = v[8];
    const ux = v[1], uy = v[5], uz = v[9];
    const bx = v[2], by = v[6], bz = v[10]; // +Z back axis; forward = -b
    const tx = v[12], ty = v[13], tz = v[14];
    const ex = -(rx * tx + ux * ty + bx * tz);
    const ey = -(ry * tx + uy * ty + by * tz);
    const ez = -(rz * tx + uz * ty + bz * tz);
    eye ??= [ex, ey, ez];
    target ??= [ex - bx, ey - by, ez - bz];
    up ??= [ux, uy, uz];
  }
  eye ??= [0, 1.5, 4];
  target ??= [0, 0, 0];
  up ??= [0, 1, 0];
  const given = camera.fovY ?? camera.fov ?? 48;
  const fov = given > 3.2 ? (given * Math.PI) / 180 : given;
  return { ...camera, eye, target, up, fov, near: camera.near ?? 0.05, far: camera.far ?? 1000 };
}

/** Synthesize a 64x32 importance-sampled equirectangular HDRI matching the active scene environment (sky + sun disc + studio softboxes). */
function synthesizeEnvHdriForPathTrace(env, w = 64, h = 32) {
  const rgba = new Float32Array(w * h * 4);
  const sunDir = env?.sunDir ?? [0.4, 0.72, 0.56];
  const sl = Math.hypot(sunDir[0], sunDir[1], sunDir[2]) || 1;
  const sx = sunDir[0] / sl, sy = sunDir[1] / sl, sz = sunDir[2] / sl;
  const sunCol = env?.sunColor ?? [1, 0.95, 0.86];
  const sunI = Math.max(0, Number(env?.sunIntensity ?? 3.5));
  const zen = env?.skyZenith ?? [0.18, 0.34, 0.68];
  const hor = env?.skyHorizon ?? [0.68, 0.78, 0.92];
  const gnd = env?.groundColor ?? [0.16, 0.14, 0.12];
  const amb = Math.max(0.05, Number(env?.ambientIntensity ?? 1.0));
  const isStudio = env?.preset === 'studio';
  const boxes = isStudio ? (env?.softboxes ?? []) : [];
  for (let iy = 0; iy < h; iy++) {
    const theta = ((iy + 0.5) / h) * Math.PI;
    const cosT = Math.cos(theta), sinT = Math.sin(theta);
    for (let ix = 0; ix < w; ix++) {
      const phi = ((ix + 0.5) / w) * Math.PI * 2;
      const dx = sinT * Math.cos(phi), dy = cosT, dz = sinT * Math.sin(phi);
      let r, g, b;
      if (dy >= 0) {
        const t = Math.pow(dy, 0.55);
        r = (hor[0] + (zen[0] - hor[0]) * t) * amb;
        g = (hor[1] + (zen[1] - hor[1]) * t) * amb;
        b = (hor[2] + (zen[2] - hor[2]) * t) * amb;
      } else {
        const t = Math.min(1, -dy * 2.5);
        r = (hor[0] * 0.5 + (gnd[0] - hor[0] * 0.5) * t) * amb;
        g = (hor[1] * 0.5 + (gnd[1] - hor[1] * 0.5) * t) * amb;
        b = (hor[2] * 0.5 + (gnd[2] - hor[2] * 0.5) * t) * amb;
      }
      if (!isStudio && sunI > 0) {
        const dS = dx * sx + dy * sy + dz * sz;
        if (dS > 0.92) {
          const lobe = Math.exp(-Math.max(0, 1 - dS) * 140) * sunI * 12.0;
          r += sunCol[0] * lobe; g += sunCol[1] * lobe; b += sunCol[2] * lobe;
        }
      }
      for (const bx of boxes) {
        if (!bx || !(bx.intensity > 0)) continue;
        const bd = bx.dir ?? [0, 1, 0];
        const bl = Math.hypot(bd[0], bd[1], bd[2]) || 1;
        const dB = (dx * bd[0] + dy * bd[1] + dz * bd[2]) / bl;
        if (dB > 0.6) {
          const lobe = Math.pow(Math.max(0, dB), 10) * bx.intensity * 1.5;
          const bc = bx.color ?? [1, 1, 1];
          r += bc[0] * lobe; g += bc[1] * lobe; b += bc[2] * lobe;
        }
      }
      const o = (iy * w + ix) * 4;
      rgba[o] = r; rgba[o + 1] = g; rgba[o + 2] = b; rgba[o + 3] = 1;
    }
  }
  return { rgba, width: w, height: h };
}

export class Phase3Extension {
  constructor(host) {
    this.host = host;
    this.needsHdr = false;
    this.state = {
      taau: null, xegtao: null, froxelFog: null, decals: null, areaLights: null,
      dof: null, reflectionProbes: null, style: null, gi: null,
      preSkin: null, autoExposure: null, pathTracer: null,
    };
    this._areaLightList = [];
    this._turns = {};
    this._taauMotionReq = false;
    this._prevInstanceBuf = null;
    this._prevInstanceBytes = 0;
    this.stats = { decals: 0, areaLights: 0, reflectionProbes: 0, xegtao: 0, froxelFog: 0, taau: 0, dof: 0, style: 0, autoExposure: 0, motion: 0 };
  }

  /** Single shared `PreSkinSystem` owned by renderer (eliminates duplicate pre-skin instances). */
  get preSkinSystem() { return this.host.getRenderer?.()?._preSkin ?? null; }

  /** Single shared `MotionVectorPass` owned by renderer when requested by TAAU or preSkin. */
  get motionPass() {
    const r = this.host.getRenderer?.();
    return (this._taauMotionReq || r?._preSkinMotionReq) ? (r?._motionPass ?? null) : null;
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

  get hasActiveDecals() {
    return Boolean(this.state.decals && this.state.decals.count > 0);
  }

  get decalUniformBuffer() {
    return this.state.decals?.uniformBuffer ?? null;
  }

  get needsDepth() {
    return Boolean(
      this.motionPass
      || this.state.taau
      || this.state.xegtao
      || this.state.froxelFog
      || this.state.reflectionProbes?.pool?.count
      || this.state.dof?.enabled
      || this.state.style,
    );
  }

  get needsOpaqueColor() {
    return Boolean(
      this.state.reflectionProbes?.pool?.count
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
      || this.state.reflectionProbes?.pool?.count
      || this.state.dof?.enabled
      || this.state.style
      || this.state.autoExposure?.isEnabled?.(),
    );
  }

  _setMotionReq(_slot, want) {
    if (this._taauMotionReq === want) return;
    this._taauMotionReq = want;
    this.host.requestMotionVectors(want);
  }

  async _syncMotionPass() {
    const r = this.host.getRenderer?.();
    if (this._taauMotionReq && r?._motionPassLoading) await r._motionPassLoading;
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

    const off = !arg || (typeof arg === 'object' && arg.enabled === false);

    if (name === 'taau') {
      const r = this.host.getRenderer?.();
      this.state.taau?.destroy?.(); this.state.taau = null;
      if (off) {
        this._setMotionReq('taau', false);
        await this._syncMotionPass(device, targets);
        if (this._taauOwnsDrs && r?.setDrsScale) { r.setDrsScale(1.0, true); this._taauOwnsDrs = false; }
        this._updateNeedsHdr();
        this.host.onExtTargetsChanged?.(false);
        return null;
      }
      const { TaauUpscaler } = await import('./taau.mjs');
      if (this.host.getDevice() !== device) return null;
      const opts = typeof arg === 'object' ? arg : { preset: typeof arg === 'string' ? arg : 'quality' };
      const mode = opts.mode ?? (caps.isMobileTbdr ? 'sgsr2' : 'taau');
      const tu = new TaauUpscaler(device, { ...opts, mode, displayWidth: targets.width, displayHeight: targets.height });
      this.state.taau = tu;
      // Drive renderer DRS scale from TAAU preset/scale unless caller explicitly pinned a custom DRS scale first.
      if (r?.setDrsScale && (this._taauOwnsDrs || (r.getDrsScale?.() ?? 1) >= 0.999)) {
        r.setDrsScale(tu.scale, true);
        this._taauOwnsDrs = true;
      }
      this._setMotionReq('taau', true);
      await this._syncMotionPass(device, targets);
      this._updateNeedsHdr();
      this.host.onExtTargetsChanged?.(true);
      return tu;
    }

    if (name === 'xegtao') {
      this.state.xegtao?.destroy?.(); this.state.xegtao = null;
      if (off) {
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
      if (off) {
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
      const turn = (this._turns.decals = (this._turns.decals ?? 0) + 1);
      const list = Array.isArray(arg) ? arg : (Array.isArray(arg?.items) ? arg.items : []);
      const world = this.host.getWorld?.();
      if (!list.length) {
        this.state.decals?.destroy?.(); this.state.decals = null;
        this._decalTexMats = [];
        this._decalTexWorld = null;
        world?.setDecalMaterials?.([]);
        await this.host.syncDecalsState?.(false, null);
        this._updateNeedsHdr();
        this.host.onExtTargetsChanged?.(false);
        return null;
      }
      const { DecalManager, DECAL_FLAGS, CLUSTER_DECALS_WGSL, injectSurfaceDecalsWgsl } = await import('./ltc-decals.mjs');
      if (this.host.getDevice() !== device || this._turns.decals !== turn) return null;
      this.state.decals?.destroy?.();
      this._decalFlags = DECAL_FLAGS;
      this._clusterDecalsWgsl = CLUSTER_DECALS_WGSL;
      this._decalInjectFn = injectSurfaceDecalsWgsl;
      const mgr = new DecalManager();
      const decalMats = [];
      for (const d of list) {
        const rec = mgr.addDecal(d);
        if (rec.visible === false) continue;
        if (rec.baseColorTexture || rec.normalTexture || rec.metallicRoughnessTexture || rec.emissiveTexture) {
          decalMats.push({
            label: `decal:${rec.id}`,
            look: {
              layer: 'opaque',
              opacity: 1,
              baseColorTexture: rec.baseColorTexture ?? null,
              normalTexture: rec.normalTexture ?? null,
              metallicRoughnessTexture: rec.metallicRoughnessTexture ?? null,
              emissiveTexture: rec.emissiveTexture ?? null,
            },
            textures: null,
            oldTextures: null,
            images: null,
            decalRef: rec,
          });
        }
      }
      this.state.decals = mgr;
      this._decalTexMats = decalMats;
      const liveWorld = this.host.getWorld?.();
      this._decalTexWorld = liveWorld ?? null;
      if (liveWorld?.setDecalMaterials) {
        liveWorld.setDecalMaterials(decalMats);
        this.host.syncWorld?.();
      }
      this._syncDecalTextureSlots();
      mgr.uploadUniform(device, null, 0);
      await this.host.syncDecalsState?.(mgr.count > 0, injectSurfaceDecalsWgsl);
      this._updateNeedsHdr();
      this.host.onExtTargetsChanged?.(this.needsHdr);
      return mgr;
    }

    if (name === 'areaLights') {
      const turn = (this._turns.areaLights = (this._turns.areaLights ?? 0) + 1);
      this._areaLightList = Array.isArray(arg) ? arg : (Array.isArray(arg?.items) ? arg.items : []);
      const renderer = this.host.getRenderer?.();
      if (!this._areaLightList.length) {
        this.state.areaLights?.destroy?.(); this.state.areaLights = null;
        this._updateNeedsHdr();
        await renderer?._syncAreaLightsState?.(null);
        this.host.onExtTargetsChanged?.(false);
        return null;
      }
      const mod = await import('./ltc-decals.mjs');
      if (this.host.getDevice() !== device || this._turns.areaLights !== turn) return null;
      if (this.state.areaLights && !this.state.areaLights.disposed) {
        this.state.areaLights.setLights(this._areaLightList, renderer?._rteActive ? renderer._rteOrigin : null);
      } else {
        this.state.areaLights = new mod.LtcAreaLightManager(device, this._areaLightList);
      }
      this._updateNeedsHdr();
      await renderer?._syncAreaLightsState?.(mod);
      this.host.onNeedsFrame();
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
      if (Number.isFinite(res?.exposure)) {
        if (res.exposure < 0.05) {
          warnOnce("cameraExposure requested an exposure below the renderer's 0.05 floor (the composite shader clamps exposure to at least 0.05, so brighter EV100 camera settings produce the same brightness). Use environment.exposure (>= 0.05) or autoExposure: true instead.");
        }
        this.host.setExposure(res.exposure);
      }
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
      const turn = (this._turns.reflectionProbes = (this._turns.reflectionProbes ?? 0) + 1);
      const list = Array.isArray(arg) ? arg : (Array.isArray(arg?.items) ? arg.items : []);
      if (!list.length) {
        this.state.reflectionProbes?.destroy?.();
        this.state.reflectionProbes = null;
        this._updateNeedsHdr();
        this.host.onExtTargetsChanged?.(false);
        await this.host.syncLocalProbesState?.(false, null);
        return null;
      }
      const [{ LocalProbePool, LocalProbeCompositePass, injectLocalProbeWgsl }, { bakeReflectionProbesOp }] = await Promise.all([
        import('./ssr-probes.mjs'),
        import('./cubemap-probes.mjs'),
      ]);
      if (this.host.getDevice() !== device || this._turns.reflectionProbes !== turn) return null;
      const renderer = this.host.getRenderer?.();
      if (renderer?._bg?._g3Map) renderer._bg._g3Map.clear();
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
        lastRte: [0, 0, 0],
        get count() { return pool.count; },
        get probes() { return pool.probes; },
        listProbes: () => pool.listProbes(),
        selectProbes: (pos, maxCount) => pool.selectProbes(pos, maxCount),
        destroy() { pool.destroy(); pass.destroy(); descs.clear(); },
      };
      this.state.reflectionProbes = state;
      if (renderer?.initialized && !renderer.disposed && !renderer.deviceLost) {
        await bakeReflectionProbesOp(renderer, state, null);
      }
      if (this.host.getDevice() !== device || this._turns.reflectionProbes !== turn) return null;
      this._updateNeedsHdr();
      this.host.onExtTargetsChanged?.(true);
      await this.host.syncLocalProbesState?.(true, injectLocalProbeWgsl);
      this.host.onNeedsFrame();
      return state;
    }

    if (name === 'style') {
      const turn = (this._turns.style = (this._turns.style ?? 0) + 1);
      const mode = typeof arg === 'string' ? arg : arg?.mode;
      if (!mode || mode === 'pbr') {
        this.state.style?.destroy?.(); this.state.style = null;
        this._updateNeedsHdr();
        this.host.onExtTargetsChanged?.(false);
        return null;
      }
      const mod = await import('./style-toon.mjs');
      if (this.host.getDevice() !== device || this._turns.style !== turn) return null;
      this.state.style?.destroy?.();
      const raw = typeof arg === 'object' && arg !== null ? arg : { mode };
      if (mode === 'lowpoly') warnOnce('setStyle("lowpoly"): low-poly flat-normal surface shading is not yet wired into mesh PBR pipelines; skipping no-op post pass unless outlines/bands are requested.');
      for (const k of UNIMPLEMENTED_STYLE_KEYS) {
        if (raw[k] !== undefined) warnOnce(`setStyle(): option "${k}" is not yet wired into GPU mesh shading and has no visual effect.`);
      }
      const norm = (mode === 'toon' || mode === 'lowpoly') ? normalizeStyle(raw) : raw;
      const opts = { ...raw, ...norm };
      if (mode === 'lowpoly') {
        if (raw.outlineWidth === undefined) opts.outlineWidth = 0;
        if (raw.bands === undefined && raw.celBands === undefined) { opts.bands = 0; opts.celBands = 0; }
      }
      if (raw.outlineColor != null && (Array.isArray(raw.outlineColor) || ArrayBuffer.isView(raw.outlineColor)) && raw.outlineColor.length >= 4 && Number.isFinite(Number(raw.outlineColor[3]))) {
        opts.outlineColor = [...(norm.outlineColor ?? parseColorLinear(raw.outlineColor, [0.08, 0.07, 0.11])), Number(raw.outlineColor[3])];
      } else if (opts.outlineColor != null && !Array.isArray(opts.outlineColor)) {
        opts.outlineColor = parseColorLinear(opts.outlineColor, [0.08, 0.07, 0.11]);
      }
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
      const r = this.host.getRenderer?.();
      const ps = r ? await r.setPreSkin(arg) : null;
      if (arg && r?._motionPassLoading) await r._motionPassLoading;
      this._updateNeedsHdr();
      return arg ? { preSkinSystem: ps, motionPass: this.motionPass } : null;
    }

    if (name === 'pathTrace') {
      const { camera, opts = {} } = arg ?? {};
      const [{ sceneToBuffers }, { BoundedPathTracer }] = await Promise.all([import('./scene-buffers.mjs'), import('./pathtrace.mjs')]);
      if (this.host.getDevice() !== device) return null;
      const r = this.host.getRenderer?.();
      const scene = opts.scene ?? this.host.getScene() ?? { objects: [] };
      const w = Math.max(1, (opts.width ?? targets.width) | 0);
      const h = Math.max(1, (opts.height ?? targets.height) | 0);
      const worldVer = `${r?._world?.shadowVersion ?? 0}:${r?._world?.scatterVersion ?? 0}:${r?._textures?.rebuildCount ?? 0}`;
      const env = r?._settings?.environment ?? null;
      const envKey = env ? `${env.preset}:${env.sunDir}:${env.sunIntensity}:${env.sunColor}:${env.skyZenith}:${env.skyHorizon}:${env.ambientIntensity}:${env.hdriIntensity}:${env.hdriRotation}` : 'default';
      let pt = this.state.pathTracer;
      const needRebuild = !pt || Boolean(opts.reset) || pt.width !== w || pt.height !== h || this._ptSceneRef !== scene || this._ptWorldVer !== worldVer;
      if (needRebuild) {
        const materialImages = new Map();
        const world = r?._world;
        if (world?.bySource) {
          for (const [srcMat, matRec] of world.bySource) {
            if (matRec?.images) {
              materialImages.set(srcMat, matRec.images);
              if (matRec.look) materialImages.set(matRec.look, matRec.images);
            }
          }
        }
        const packed = sceneToBuffers(scene, {
          ...opts,
          ...(materialImages.size > 0 ? { materialImages, customLayerMap: world?.baker?.customLayerMap ?? null } : null),
        });
        pt?.packedScene?.destroy?.();
        pt?.destroy?.();
        pt = new BoundedPathTracer(device, { width: w, height: h, ...opts });
        pt.setScene(packed);
        this.state.pathTracer = pt;
        this._ptSceneRef = scene;
        this._ptWorldVer = worldVer;
        this._ptEnvKey = null;
        this._ptCamKey = null;
      }
      if (r?._textures?.views) {
        const tv = r._textures.views();
        const plainAlb = r._plain?.albedo?.view ?? null;
        pt.setMaterialTextures({
          albedoView: tv.main?.albedoView ?? plainAlb,
          extAlbedoView: tv.ext?.albedoView ?? plainAlb,
          sampler: r._sRep ?? null,
        });
      }
      if (env && this._ptEnvKey !== envKey) {
        const envImg = opts.hdriRgba ? { rgba: opts.hdriRgba, width: opts.hdriWidth ?? 64, height: opts.hdriHeight ?? 32 } : synthesizeEnvHdriForPathTrace(env);
        pt.setHdri(envImg.rgba, envImg.width, envImg.height);
        this._ptEnvKey = envKey;
      }
      if (camera) {
        const normCam = normalizePathTraceCamera(camera);
        const camKey = `${normCam.eye}:${normCam.target}:${normCam.up}:${normCam.fov.toFixed(6)}`;
        if (this._ptCamKey !== null && this._ptCamKey !== camKey) pt.reset();
        this._ptCamKey = camKey;
        const enc = device.createCommandEncoder();
        pt.renderSlice(enc, normCam, opts);
        device.queue.submit([enc.finish()]);
      }
      return pt;
    }

    return null;
  }

  motionCtx(renderer, ctx) {
    const targets = this.host.getTargets();
    const world = this.host.getWorld();
    const dv = targets.resolvedDepthView ?? targets.depthView;
    const depthFormat = dv === renderer?._rt?.dv && renderer?._stencilActive ? 'depth24plus-stencil8' : 'depth32float';
    return {
      frameMatBg: targets.mainSceneBindGroup,
      depthView: dv,
      depthFormat,
      motionView: targets.motionView,
      prevInstanceBuf: renderer?._preSkin?.prevInstanceBuf ?? this.preSkinSystem?.prevInstanceBuf ?? this._prevInstanceBuf ?? null,
      preSkin: renderer?._preSkinActive ? renderer._preSkin : (this.preSkinSystem ?? null),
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

  _syncDecalTextureSlots() {
    const mgr = this.state.decals, mats = this._decalTexMats, F = this._decalFlags;
    if (!mgr || !mats?.length || !F) return false;
    let changed = false;
    for (let i = 0; i < mats.length; i++) {
      const dm = mats[i], rec = dm.decalRef, img = dm.images;
      const nextLayer = img && img.layer >= 0 ? img.layer : -1;
      let nextFlags = 0;
      if (nextLayer >= 0) {
        if (dm.look.baseColorTexture) nextFlags |= F.HAS_ALBEDO_TEX;
        if (dm.look.normalTexture) nextFlags |= F.HAS_NORMAL_TEX;
        if (dm.look.metallicRoughnessTexture) nextFlags |= F.HAS_MR_TEX;
        if (dm.look.emissiveTexture) nextFlags |= F.HAS_EMISSIVE_TEX;
        if ((img.flags & 16) !== 0) nextFlags |= F.USE_EXT_ARRAY;
      }
      if (rec.layerIndex !== nextLayer || rec.texFlags !== nextFlags) {
        rec.layerIndex = nextLayer;
        rec.texFlags = nextFlags;
        mgr.dirty = true;
        changed = true;
      }
    }
    return changed;
  }

  /** Sync decal texture atlas layers & upload <= 16 KB `u_decals` uniform buffer for this frame. */
  syncDecalsForFrame(device, world, rteOrigin = null, pickMaskLen = 0) {
    const mgr = this.state.decals;
    if (!mgr || !device || !mgr.count) return null;
    if (this._decalTexMats?.length && world && this._decalTexWorld !== world) {
      this._decalTexWorld = world;
      world.setDecalMaterials?.(this._decalTexMats);
      this.host.syncWorld?.();
    }
    this._syncDecalTextureSlots();
    const res = mgr.uploadUniform(device, rteOrigin, pickMaskLen);
    return { ...res, version: mgr.version, f32: mgr._lastPackedF32 };
  }

  /** Dispatch 16x9x32 clustered decal assignment into `_clusterBuffer` (after the 2 MiB sun-tile reserve) & `_clusterList`. */
  encodeClusterDecals(enc, device, frameBuf, clusterBuf, clusterListBuf, clusterCount) {
    const mgr = this.state.decals;
    const uniBuf = mgr?.uniformBuffer;
    if (!mgr || !mgr.count || !uniBuf || !device || !this._clusterDecalsWgsl) return 0;
    if (!this._decalClusterPipe || this._decalClusterDev !== device) {
      this._decalClusterDev = device;
      const C = GPUShaderStage.COMPUTE;
      this._decalClusterBgl = device.createBindGroupLayout({
        label: 'cluster-decals-bgl',
        entries: [
          { binding: 0, visibility: C, buffer: { type: 'uniform' } },
          { binding: 1, visibility: C, buffer: { type: 'uniform' } },
          { binding: 2, visibility: C, buffer: { type: 'storage' } },
          { binding: 3, visibility: C, buffer: { type: 'storage' } },
        ],
      });
      const mod = device.createShaderModule({ label: 'cluster-decals-wgsl', code: this._clusterDecalsWgsl });
      this._decalClusterPipe = device.createComputePipeline({
        label: 'cluster-decals-pipe',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this._decalClusterBgl] }),
        compute: { module: mod, entryPoint: 'cs_cluster_decals' },
      });
      this._decalClusterBg = null;
    }
    const ck = this._decalClusterRefs;
    if (!this._decalClusterBg || !ck || ck[0] !== frameBuf || ck[1] !== uniBuf || ck[2] !== clusterBuf || ck[3] !== clusterListBuf) {
      this._decalClusterRefs = [frameBuf, uniBuf, clusterBuf, clusterListBuf];
      this._decalClusterBg = device.createBindGroup({
        label: 'cluster-decals-bg',
        layout: this._decalClusterBgl,
        entries: [
          { binding: 0, resource: { buffer: frameBuf } },
          { binding: 1, resource: { buffer: uniBuf } },
          { binding: 2, resource: { buffer: clusterBuf } },
          { binding: 3, resource: { buffer: clusterListBuf } },
        ],
      });
    }
    const pass = enc.beginComputePass({ label: 'cluster-decals' });
    pass.setPipeline(this._decalClusterPipe);
    pass.setBindGroup(0, this._decalClusterBg);
    pass.dispatchWorkgroups(Math.ceil(clusterCount / 64), 1, 1);
    pass.end();
    this.stats.decals++;
    return 1;
  }

  /** Post-opaque live overlays: local reflection probes onto rt.hv (decals & LTC area lights now evaluate directly in surface shaders). */
  encodePostOpaque(enc, r, { depthView, opaqueView, targetView, gb0View = null, gb1View = null, width, height, drsW, drsH }) {
    let calls = 0;
    const d = this.host.getDevice();
    if (!d || !depthView || !targetView) return 0;
    const activeRte = r._rteActive ? r._rteOrigin : null;
    if (this.state.reflectionProbes?.pool?.count && opaqueView && opaqueView !== targetView) {
      const rp = this.state.reflectionProbes;
      const ox = Number(activeRte?.[0]) || 0, oy = Number(activeRte?.[1]) || 0, oz = Number(activeRte?.[2]) || 0;
      const lr = rp.lastRte ?? (rp.lastRte = [0, 0, 0]);
      if (rp.pool.dirty || !rp.pool.gpuBuffer || ox !== lr[0] || oy !== lr[1] || oz !== lr[2]) {
        rp.pool.upload(d, activeRte);
        lr[0] = ox; lr[1] = oy; lr[2] = oz;
      }
      const envSrc = r._hdri ?? r._skyBaker ?? r._hdriFallback;
      const n = rp.pass.encode(enc, {
        frameBuf: r._frameBuffer,
        depthView,
        opaqueView,
        targetView,
        gb0View,
        gb1View,
        hdriEnvView: envSrc?.envView ?? null,
        probePool: rp.pool,
        width,
        height,
        drsW,
        drsH,
        // Pool was just synced for activeRte (including returns to [0,0,0]); pass null so pass.encode never double-uploads.
        rteOrigin: null,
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
    const tsWrites = xe.aoOnly
      ? { prefilter: r._tsWrites?.('aoPrefilter'), main: r._tsWrites?.('aoMain'), denoise: r._tsWrites?.('aoDenoise') }
      : { main: r._tsWrites?.('aoMain') };
    xe.execute(enc, {
      depthView,
      colorView,
      near: r._fF[55] || 0.1,
      far: r._fF[59] || 1000.0,
      fovY: radFov,
      frameIndex: r._frame,
      tsWrites,
    });
    this.stats.xegtao++;
    return xe.aoOnly ? 3 : 2;
  }

  /** Live post-processing chain (FroxelFog apply, TAAU upscale/sharpen, Bokeh DoF, Stylized JFA Outlines, Auto-Exposure). */
  encodePostProcess(enc, r, { ctx, eye, depthView, depthTex = null, motionView, width, height, drsW, drsH }) {
    let calls = 0;
    const rt = r._rt;
    if (!rt.h || !rt.hv) return 0;
    const near = r._fF[55] || 0.1;
    const far = r._fF[59] || 1000.0;
    const env = r._settings.environment;

    if (this.state.froxelFog && !this.state.froxelFog.disposed && depthView) {
      const ff = this.state.froxelFog;
      const hdri = r._hdri?.isActive ? r._hdri : null;
      const sh = hdri?.shCoeffs ?? hdri?.sh ?? null;
      const ambCol = sh
        ? [
          Math.max(0, sh[0] * 0.28209479 * (env.hdriIntensity ?? 1)),
          Math.max(0, sh[1] * 0.28209479 * (env.hdriIntensity ?? 1)),
          Math.max(0, sh[2] * 0.28209479 * (env.hdriIntensity ?? 1)),
        ]
        : env.skyHorizon;
      const sunShStr = r._fF[127] || 0;
      const sunBias1 = r._fF[288] < 0 ? (r._lastWideBias?.depthBias ?? 0.00075) : r._fF[290];
      ff.execute(enc, {
        invViewProj: r._invViewProj,
        prevViewProj: r._prevViewProj ?? r._steadyViewProj,
        camPos: eye,
        rteOrigin: r._rteActive ? r._rteOrigin : null,
        sunDir: env.sunDir,
        sunPower: env.sunIntensity,
        sunColor: env.sunColor,
        ambientColor: ambCol,
        fogColor: ff.color ?? [1, 1, 1],
        shadowMap: sunShStr > 0.001 ? r._sunShadow : null,
        shadowSampler: r._sCmp,
        shadowStrength: sunShStr,
        shadowViewProj0: r._sunMatrices?.[0],
        shadowViewProj1: r._sunMatrices?.[1],
        shadowViewProj2: r._sunMatrices?.[2],
        shadowViewProj3: r._sunMatrices?.[3],
        shadowSize: r._fF[124],
        shadowNormalBias: r._fF[125],
        shadowBias0: r._fF[126],
        shadowBias1: sunBias1,
        shadowCascade: r._fF.subarray(288, 292),
        shadowExtra: r._fF.subarray(388, 392),
        shadowBiasExtra: r._fF.subarray(392, 396),
        lightData: r._lightData,
        lightCount: r._settings.lights.length,
        localShadowMap: r._localShadows > 0 ? r._localShadow : null,
        localShadowMatrices: r._localShadows > 0 ? r._lightMatrixBuffer : null,
        localShadowCount: r._localShadows,
        near,
        time: ctx.time,
        frameIndex: ctx.frameIndex,
        reset: r._taaReset,
      });
      calls++;
      calls += ff.executeApply(enc, {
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

    let taauRan = false;
    if (this.state.taau && !this.state.taau.disposed && depthView) {
      const tu = this.state.taau;
      if (tu.displayWidth !== width || tu.displayHeight !== height) tu.resize(width, height);
      const srcDepthTex = depthTex ?? (rt.od && depthView === rt.odv ? rt.od : (rt.d && !r._stencilActive && (rt.d.sampleCount ?? 1) === 1 ? rt.d : rt.od ?? null));
      const res = tu.execute(enc, {
        colorView: rt.hv,
        depthView,
        depthTex: srcDepthTex,
        prevDepthView: tu.getPrevDepthView?.(drsW, drsH) ?? null,
        motionView: motionView ?? null,
        reactiveView: rt.rxv ?? null,
        renderWidth: drsW,
        renderHeight: drsH,
        frameIndex: r._frame,
        near,
        far,
        reset: r._taaReset,
      });
      if (res?.outputTex) {
        enc.copyTextureToTexture({ texture: res.outputTex }, { texture: rt.h }, [width, height, 1]);
        taauRan = true;
      }
      r._taaReset = false;
      calls += 2;
      this.stats.taau++;
    }
    const postW = taauRan ? width : drsW;
    const postH = taauRan ? height : drsH;

    if (this.state.dof && !this.state.dof.disposed && this.state.dof.enabled && depthView) {
      const dof = this.state.dof;
      if (dof.width !== width || dof.height !== height) dof.resize(width, height);
      dof.execute(enc, { colorView: rt.hv, depthView, near, far });
      calls += 1 + dof.executeComposite(enc, { targetView: rt.hv, width, height, drsW: postW, drsH: postH });
      this.stats.dof++;
    }

    if (this.state.style && !this.state.style.disposed && this.state.style.execute && !this.state.style.isNoOp && depthView) {
      const st = this.state.style;
      const stW = Math.max(16, (postW || width) | 0);
      const stH = Math.max(16, (postH || height) | 0);
      if (st.width !== stW || st.height !== stH) st.resize?.(stW, stH);
      const res = st.execute(enc, { colorView: rt.hv, depthView, near, far });
      if (res?.outputTex) {
        enc.copyTextureToTexture({ texture: res.outputTex }, { texture: rt.h }, [Math.min(st.width, width), Math.min(st.height, height), 1]);
        calls += 2;
        this.stats.style++;
      }
    }

    if (this.state.gi?.scheduleFrame) {
      this.state.gi.scheduleFrame();
      if (ctx.giRayBuffers && this.state.gi.update) {
        this.state.gi.update(enc, ctx.giRayBuffers);
        calls++;
      }
    }

    if (this.state.autoExposure && !this.state.autoExposure.disposed && this.state.autoExposure.isEnabled?.()) {
      this.state.autoExposure.execute(enc, rt.hv, postW, postH, ctx.dt);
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
        fogColor: this.state.froxelFog.color ?? [1, 1, 1],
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
    this._decalTexWorld?.setDecalMaterials?.([]);
    this._decalTexMats = [];
    this._decalTexWorld = null;
    this._decalClusterPipe = this._decalClusterBgl = this._decalClusterBg = this._decalClusterRefs = this._decalClusterDev = null;
    try { this.state.pathTracer?.packedScene?.destroy?.(); } catch { /* gone */ }
    for (const k of Object.keys(this.state)) {
      try { this.state[k]?.destroy?.(); } catch { /* gone */ }
      this.state[k] = null;
    }
    try { this._prevInstanceBuf?.destroy?.(); } catch { /* gone */ }
    this._prevInstanceBuf = null;
    this._prevInstanceBytes = 0;
    this.needsHdr = false;
  }
}
