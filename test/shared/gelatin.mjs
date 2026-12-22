// gelatin adapter, for both of its graphics-card backends. It uses the documented mountViewer API, and the renderer behind it only for what the handle does not have: an orthographic camera, and the device.
import { Cam, Shot, Unsupported, W, H, raf } from './lib.mjs';
const R = '/src/';
/** Tests of something only WebGPU has. On WebGL 2 they are reported as missing. */
const WEBGPU_ONLY = 'WebGL 2 has no';
export async function make(stage, o = {}, backend = 'webgpu') {
  const { mountViewer, createScene, geom } = await import(R + 'index.mjs'), gpu = backend === 'webgpu';
  const only = (what) => { if (!gpu) throw new Unsupported(`${WEBGPU_ONLY} ${what}`); };
  if (o.taa) only('TAA');
  const v = await mountViewer(stage, null, {
    preferredBackend: backend, strictBackend: true, maxDpr: 1, continuous: false, autoFrame: false, pauseWhenHidden: false,
    msaa: 4, ssao: !!o.ao, ssgi: !!o.gi, taa: !!o.taa, ssr: !!o.ssr, shadowSize: 2048,
    ...(o.gpu ? { gpu: o.gpu } : {}),
  });
  const r = v.renderer; let skipped = false;
  const e = { name: 'gelatin', backend, v, t: 0, objs: [], by: new Map(), rts: [], rtById: new Map() };
  const mesh = (m) => m.gel ??= geom.raw({ positions: m.P, normals: m.N, uvs: m.U.map((q, i) => i & 1 ? 1 - q : q), // gelatin puts image row 0 at v=0 (glTF style)
    indices: m.I });
  const tex = (i, srgb) => i && (i.url ?? { rgba: i.rgba, width: i.width, height: i.height, srgb });
  const mat = (m) => {
    const d = { color: m.color ?? [.8, .8, .8], roughness: m.rough ?? .8, metallic: m.metal ?? 0, emissive: m.emissive, emissiveIntensity: m.emissive ? 1 : undefined, doubleSided: m.doubleSided, alphaCutoff: m.alphaCutoff, uvScale: 1 };
    if (m.map) d.baseColorTexture = tex(m.map, true); if (m.normalMap) d.normalTexture = tex(m.normalMap, false); if (m.roughMap) d.metallicRoughnessTexture = tex(m.roughMap, false);
    if (m.opacity !== undefined) Object.assign(d, { opacity: m.opacity, layer: 'wboit' });
    if (m.glass) Object.assign(d, { layer: 'glass', transmission: 1, ior: m.ior ?? 1.01, thickness: m.thickness ?? .05, roughness: m.rough ?? 0, color: m.color ?? [1, 1, 1] });
    for (const k in d) d[k] === undefined && delete d[k]; return d;
  };
  const trs = (x) => ({ pos: x.pos ?? [0, 0, 0], quat: x.quat ?? null, rot: [0, 0, 0], scale: x.scale ?? [1, 1, 1] });
  const pose = (c) => ({
    eye: c.eye, target: c.target, up: c.up, fovDeg: c.fov, near: c.near, far: c.far,
    ...(c.ortho ? { ortho: true, orthoHeight: c.ortho } : { ortho: false }),
  });
  const live = (ok, how) => { if (!ok) throw new Error(how + ' returned ' + ok); return how; };
  const build = async () => {
    const s = e.spec, env = s.env ?? {}, bg = env.bg ?? [.25, .3, .4];
    if (s.objects.some((x) => x.meshlet)) only('meshlets');
    for (const t of e.rts) t.rt.dispose(); e.rts = []; e.rtById.clear();
    const sc = createScene({ preset: 'coastal', cloudCoverage: 0, fogDensity: env.fog ?? 0, fogHeightFalloff: 0.0001, bloomStrength: 0, vignette: 0, exposure: 1, waterLevel: -10000, sunDir: env.sunDir ?? [.3, .8, .5], sunColor: [1, 1, 1], sunIntensity: env.sun ?? 3, ambientIntensity: env.ambient ?? .6, shadowStrength: env.shadows === false ? 0 : 1, skyZenith: bg, skyHorizon: bg, groundColor: bg });
    for (const x of e.objs) { if (x.meshlet) continue; const m = sc.addMaterial(mat(x.mat)); sc.add(x.id, mesh(x.mesh), m, { ...trs(x), castShadow: x.cast !== false, visible: x.visible !== false, ...(x.mat.glass ? { layer: 'glass' } : {}) }); }
    const ml = e.objs.filter((x) => x.meshlet).map((x) => [x, sc.addMaterial(mat(x.mat))]);
    sc.lights = (s.lights ?? []).map((l) => ({ type: l.spot ? 'spot' : 'point', pos: l.pos, color: l.color ?? [1, 1, 1], intensity: l.power, range: l.range ?? 50, castShadow: l.shadow, ...(l.spot ? { dir: l.dir, outerCone: l.spot, innerCone: l.spot * .8 } : {}) }));
    await v.setScene(sc, { autoFrame: false }); await v.whenTexturesReady();
    if (env.hdri) await v.setHDRI(env.hdri, { intensity: 1, background: true });
    if (ml.length) {
      const M = await import(R + 'meshlet/index.mjs');
      for (const [x, mi] of ml) {
        const rt = M.attachMeshletRuntime(v, { assets: [x.mesh.gelM ??= M.buildMeshletHierarchy(mesh(x.mesh))], id: 'm_' + x.id, instances: (x.copies ?? [x.pos ?? [0, 0, 0]]).map((pos) => ({ ...trs(x), pos, materialIndex: mi, pickId: 1000 + e.rts.length })), castShadow: x.cast !== false, occlusionCulling: !!x.hiz });
        const rec = { rt, x, mi };
        e.rts.push(rec);
        e.rtById.set(x.id, rec);
      }
    }
  };
  Object.assign(e, {
    async scene(spec) {
      e.spec = spec;
      e.objs = spec.objects.slice();
      e.by.clear();
      for (const x of e.objs) e.by.set(x.id, x);
      await build();
    },
    cam(c) { e.c = c; v.setCamera(pose(c), { immediate: true }); },
    draw() {
      e.t += 1 / 60;
      v.advance(1 / 60, { waitGpu: false }).then((a) => { skipped ||= !a.rendered; });
    },
    /** Draws one frame and waits directly for GPU completion without `await raf()` phase jitter (for P-16). */
    async firstFrame() {
      e.draw();
      if (skipped) throw new Error('a frame was not drawn');
      await r.device?.queue.onSubmittedWorkDone();
      r.gl?.finish();
    },
    async frames(n = 3) { for (let i = 0; i < n; i++) { e.draw(); await raf(); } if (skipped) throw new Error('a frame was not drawn'); await r.device?.queue.onSubmittedWorkDone(); r.gl?.finish(); },
    async shot(n = 3) { await e.frames(n); e.draw(); const c = new OffscreenCanvas(W, H), x = c.getContext('2d'); x.drawImage(v.canvas, 0, 0, W, H); return new Shot(x.getImageData(0, 0, W, H).data); },
    // O(1) Map lookup (matches three.mjs:28; fixes previous O(N^2) e.objs.find bottleneck in perf_1000_moving).
    move(id, t) {
      const x = e.by.get(id);
      Object.assign(x, t);
      const m = e.rtById.get(id);
      if (m) m.rt.updateInstances([{ ...trs(x), materialIndex: m.mi }]);
      else v.updateTransform(id, trs(x));
    },
    moveById(id, t) { return v.updateTransform(id, trs({ ...e.by.get(id), ...t })); },
    color(id, c) { v.updateMaterial(id, { color: c }); },
    async add(x) { e.objs.push(x); e.by.set(x.id, x); return live(v.add({ id: x.id, mesh: mesh(x.mesh), material: mat(x.mat), transform: trs(x), castShadow: x.cast !== false }), 'viewer.add'); },
    async remove(id) {
      const x = e.by.get(id);
      e.by.delete(id);
      e.rtById.delete(id);
      if (x) {
        const idx = e.objs.indexOf(x);
        if (idx >= 0) {
          const last = e.objs.pop();
          if (idx < e.objs.length) e.objs[idx] = last;
        }
      }
      return live(v.remove(id), 'viewer.remove');
    },
    async visible(id, b) { e.by.get(id).visible = b; return live(v.setVisible(id, b), 'viewer.setVisible'); },
    async setMap(id, img) { e.by.get(id).mat.map = img; live(v.setTexture(id, 'baseColorTexture', tex(img, true)), 'viewer.setTexture'); await v.whenTexturesReady(); return 'viewer.setTexture'; },
    async setMesh(id, m) { e.by.get(id).mesh = m; return live(v.setMesh(id, mesh(m)), 'viewer.setMesh'); },
    async pick(x, y) { const h = await v.pickAt(x, y); return h.hit ? h.objectId ?? `#${h.pickId}` : null; },
    async resize(w, h) { stage.style.width = w + 'px'; stage.style.height = h + 'px'; await new Promise((q) => setTimeout(q, 250)); }, // the viewer waits 120 ms before it resizes
    canvas: () => v.canvas, device: () => (only('device'), r.device), setTAA: (b) => v.setTAA(b),
    loseDevice() {
      if (gpu) { r.device.destroy(); return; }
      const ext = r.gl?.getExtension('WEBGL_lose_context');
      if (!ext) throw new Unsupported(`${WEBGPU_ONLY} context loss simulation`);
      ext.loseContext();
      setTimeout(() => ext.restoreContext(), 100);
    },
    viewport(c, x, y, w, h) { live(v.setViews([{ rect: [0, 0, 1, 1] }, { rect: [x / W, y / H, w / W, h / H], camera: pose(c) }]), 'viewer.setViews'); },
    async renderTarget(id, c) { const t = v.renderToTexture(pose(c), { width: 256, height: 256 }); live(Boolean(t) && v.setTexture(id, 'baseColorTexture', t), 'viewer.renderToTexture and setTexture'); await v.whenTexturesReady(); },
    // The shader for lines is built when the first one is drawn, and a frame does not wait for it.
    async prim(k, p) { if (k !== 'line') throw new Unsupported(`no ${k} primitive`); live(v.drawLines('lines', p.points, { color: p.color }), 'viewer.drawLines'); e.draw(); await v.whenTexturesReady(); },
    async glb(url, o2 = {}) {
      const { loadGLB } = await import(R + 'gltf/index.mjs'), a = await loadGLB(url);
      Object.assign(a.scene.environment ??= {}, { preset: 'coastal', cloudCoverage: 0, fogDensity: 0, bloomStrength: 0, vignette: 0, waterLevel: -10000, sunDir: [.3, .8, .5], sunIntensity: 3, ambientIntensity: .6, shadowStrength: 0, skyZenith: [.25, .3, .4], skyHorizon: [.25, .3, .4], groundColor: [.25, .3, .4] });
      if (o2.empty) a.scene.objects = [];
      await v.setScene(a.scene, { autoFrame: false }); await v.whenTexturesReady();
      if (o2.clip && !o2.empty) { // exactly the recipe in llms.txt
        const A = await import(R + 'anim/index.mjs'), m = A.createAnimationMixer(A.createSkeleton(a.skins[0].joints)); a.animations.forEach((c) => m.addClip(c)); m.play(o2.clip, { loop: 'repeat' }); const q = m.update(o2.time); for (let i = 0; i < a.skins.length; i++) v.updateSkinMatrices(i, q.jointMatrices); }
      if (o2.morph) for (const [i, w] of o2.morph) if (!v.updateMorphWeights(i, w)) throw new Error('updateMorphWeights returned false');
      return a;
    },
    fields: async (pick) => { const f = await import('./fields.mjs'); return f.checkOnGpu(backend, Object.keys(f.FIELDS).filter(pick)); },
    async smoke() {
      const { defineMaterial } = await import(R + 'index.mjs'), sc = createScene({ preset: 'studio' });
      sc.add('box', geom.bevelBox(2, 2, 2, .05), defineMaterial(({ pos, mix, color }) => ({ color: mix(color('#d02020'), color('#20d040'), pos.x.mul(4).add(.5).saturate()), roughness: .6 }), { id: 'halves' }));
      const h = await mountViewer(stage, sc, { preferredBackend: backend, strictBackend: true, maxDpr: 1, autoFrame: false, continuous: false });
      h.setCamera({ eye: [0, 0, 6], target: [0, 0, 0], fovDeg: 45 }, { immediate: true }); await h.advance(.1);
      const png = await createImageBitmap(new Blob([await h.capturePNG()], { type: 'image/png' })), x = new OffscreenCanvas(W, H).getContext('2d'); x.drawImage(png, 0, 0);
      const s = new Shot(x.getImageData(0, 0, W, H).data), at = h.project('box'), pick = await h.pickAt(at.x, at.y), out = { left: s.at(W / 2 - 40, H / 2), right: s.at(W / 2 + 40, H / 2), pick, report: h.inspect(), png: [png.width, png.height] };
      h.dispose(); return out;
    },
    stats: () => v.getTelemetry(), dispose: () => v.dispose(),
  });
  return e;
}
