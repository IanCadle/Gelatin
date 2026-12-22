// three.js adapter (WebGPURenderer). Running the same checks on three.js shows that a check is fair.
import { Shot, Unsupported, W, H, raf } from './lib.mjs';
export async function make(stage, o = {}) {
  const T = await import('three/webgpu'), X = await import('three/tsl');
  const canvas = document.createElement('canvas'); stage.append(canvas);
  const r = new T.WebGPURenderer({ canvas, antialias: !o.taa, ...(o.device ? { device: o.device } : {}) }); r.setPixelRatio(1); r.setSize(W, H, false); r.toneMapping = T.AgXToneMapping; r.shadowMap.enabled = true; await r.init();
  const s = new T.Scene(), e = { name: 'three', r, s, T, by: new Map() }; let cam, draw = () => r.render(s, cam);
  const stepFrame = () => {
    if (r._nodes?.nodeFrame) {
      r._nodes.nodeFrame.update();
      r.info.frame = r._nodes.nodeFrame.frameId;
    }
    draw();
  };
  const tex = (i, srgb) => { if (i.url) return new T.TextureLoader().loadAsync(i.url).then((t) => (t.colorSpace = 'srgb', t)); const t = new T.DataTexture(i.rgba, i.width, i.height); if (srgb) t.colorSpace = 'srgb'; t.wrapS = t.wrapT = T.RepeatWrapping; t.magFilter = T.LinearFilter; t.minFilter = T.LinearMipmapLinearFilter; t.generateMipmaps = true; t.anisotropy = 8; t.flipY = true; t.needsUpdate = true; return t; };
  const geo = (m) => { if (m.three) return m.three; const g = new T.BufferGeometry(); g.setAttribute('position', new T.Float32BufferAttribute(m.P, 3)); g.setAttribute('normal', new T.Float32BufferAttribute(m.N, 3)); g.setAttribute('uv', new T.Float32BufferAttribute(m.U, 2)); g.setIndex(new T.Uint32BufferAttribute(m.I, 1)); return m.three = g; };
  const mat = async (m) => { const q = m.glass ? new T.MeshPhysicalNodeMaterial({ transmission: 1, ior: m.ior ?? 1.01, thickness: m.thickness ?? .05, roughness: m.rough ?? 0 }) : new T.MeshStandardNodeMaterial({ roughness: m.rough ?? .8, metalness: m.metal ?? 0 }); if (!m.glass) q.color.setRGB(...(m.color ?? [.8, .8, .8])); if (m.emissive) q.emissive.setRGB(...m.emissive); if (m.map) q.map = await tex(m.map, true); if (m.normalMap) q.normalMap = await tex(m.normalMap); if (m.roughMap) q.roughnessMap = await tex(m.roughMap, false); if (m.alphaCutoff) q.alphaTest = m.alphaCutoff; if (m.opacity !== undefined) { q.transparent = true; q.opacity = m.opacity; } if (m.doubleSided) q.side = T.DoubleSide; return q; };
  const put = (m, x) => { if (x.pos) m.position.set(...x.pos); if (x.quat) m.quaternion.set(...x.quat); if (x.scale) m.scale.set(...x.scale); };
  const add = async (x) => { const m = new T.Mesh(geo(x.mesh), await mat(x.mat)); m.name = x.id; put(m, x); m.castShadow = x.cast !== false && !x.mat.glass; m.receiveShadow = true; m.visible = x.visible !== false; s.add(m); e.by.set(x.id, m); if (x.meshlet && !e.ml) { const { MeshletDrawingPipeline } = await import('three/addons/pipelines/MeshletDrawingPipeline.js'); r.drawingPipeline = e.ml = new MeshletDrawingPipeline({ lodThreshold: 1 }); } };
  Object.assign(e, {
    async scene(spec) {
      spec = { ...spec, objects: spec.objects.flatMap((x) => x.copies ? x.copies.map((pos, i) => ({ ...x, id: x.id + i, pos })) : x) };
      const env = spec.env ?? {}, bg = env.bg ?? [.25, .3, .4]; s.background = new T.Color().setRGB(...bg);
      if (env.fog) s.fog = new T.FogExp2(s.background.clone(), env.fog);
      const L = new T.DirectionalLight(0xffffff, env.sun ?? 3), d = env.sunDir ?? [.3, .8, .5], l = Math.hypot(...d), R = env.shadowRange ?? 30; L.position.set(...d.map((v) => v / l * R * 2)); L.castShadow = env.shadows !== false; L.shadow.mapSize.set(2048, 2048); Object.assign(L.shadow.camera, { left: -R, right: R, top: R, bottom: -R, near: .1, far: R * 5 }); L.shadow.normalBias = .03; s.add(L, new T.AmbientLight(0xffffff, env.ambient ?? .6));
      for (const q of spec.lights ?? []) { const p = q.spot ? new T.SpotLight(0xffffff, q.power, q.range ?? 50, q.spot, .2, 2) : new T.PointLight(0xffffff, q.power, q.range ?? 50, 2); if (q.color) p.color.setRGB(...q.color); p.position.set(...q.pos); if (q.spot) { p.target.position.set(...q.pos.map((v, i) => v + q.dir[i])); s.add(p.target); } if (q.shadow) { p.castShadow = true; p.shadow.camera.near = .05; p.shadow.normalBias = .02; } s.add(p); }
      if (env.hdri) { const h = env.hdri, t = new T.DataTexture(h.data, h.width, h.height, T.RGBAFormat, T.FloatType); t.mapping = T.EquirectangularReflectionMapping; t.magFilter = t.minFilter = T.LinearFilter; t.needsUpdate = true; s.environment = s.background = t; }
      for (const x of spec.objects) await add(x);
    },
    cam(c) { e.c = c; const a = W / H; cam = c.ortho ? new T.OrthographicCamera(-c.ortho / 2 * a, c.ortho / 2 * a, c.ortho / 2, -c.ortho / 2, c.near, c.far) : new T.PerspectiveCamera(c.fov, a, c.near, c.far); cam.up.set(...c.up); cam.position.set(...c.eye); cam.lookAt(...c.target); cam.updateMatrixWorld(); e.camera = cam;
      if (o.taa && !e.pp) e.pp = import('three/addons/tsl/display/TRAANode.js').then(({ traa }) => { const p = new T.RenderPipeline(r), sp = X.pass(s, cam); sp.setMRT(X.mrt({ output: X.output, velocity: X.velocity })); p.outputNode = traa(sp.getTextureNode('output'), sp.getTextureNode('depth'), sp.getTextureNode('velocity'), cam); draw = () => p.render(); }); },
    draw() { stepFrame(); },
    /** Draws one frame and waits directly for GPU completion without `await raf()` phase jitter (for P-16). */
    async firstFrame() { await e.pp; stepFrame(); await r.backend.device.queue.onSubmittedWorkDone(); },
    async frames(n = 3) { await e.pp; for (let i = 0; i < n; i++) { stepFrame(); await raf(); } await r.backend.device.queue.onSubmittedWorkDone(); },
    async shot(n = 3) { await e.frames(n); stepFrame(); const c = new OffscreenCanvas(W, H), x = c.getContext('2d'); x.drawImage(canvas, 0, 0, W, H); return new Shot(x.getImageData(0, 0, W, H).data); },
    move(id, t) { put(e.by.get(id), t); }, moveById(id, t) { put(e.by.get(id), t); return true; },
    color(id, c) { e.by.get(id).material.color.setRGB(...c); }, async add(x) { await add(x); return 'scene.add'; },
    async remove(id) { const m = e.by.get(id); s.remove(m); m.geometry.dispose(); m.material.dispose(); e.by.delete(id); return 'scene.remove'; },
    async visible(id, b) { e.by.get(id).visible = b; return 'visible flag'; },
    async setMap(id, i) { const m = e.by.get(id).material; m.map?.dispose(); m.map = await tex(i, true); m.needsUpdate = true; return 'material.map'; },
    async setMesh(id, m) { const q = e.by.get(id); q.geometry.dispose(); q.geometry = geo(m); return 'geometry swap'; },
    async pick(x, y) { const q = new T.Raycaster(); q.setFromCamera(new T.Vector2(x / W * 2 - 1, 1 - y / H * 2), cam); return q.intersectObjects(s.children)[0]?.object.name ?? null; },
    async resize(w, h) { r.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix(); await raf(); },
    canvas: () => canvas, device: () => r.backend.device,
    viewport(c2, x, y, w, h) { const k = new T.PerspectiveCamera(c2.fov, w / h, c2.near, c2.far); k.position.set(...c2.eye); k.lookAt(...c2.target); r.setScissorTest(true); draw = () => { r.setViewport(0, 0, W, H); r.setScissor(0, 0, W, H); r.render(s, cam); r.setViewport(x, y, w, h); r.setScissor(x, y, w, h); r.render(s, k); }; },
    async renderTarget(id, c2) { const rt = new T.RenderTarget(512, 512), k = new T.PerspectiveCamera(c2.fov, 1, c2.near, c2.far); k.position.set(...c2.eye); k.lookAt(...c2.target); const m = e.by.get(id); m.material = new T.MeshBasicNodeMaterial({ map: rt.texture }); draw = () => { m.visible = false; r.setRenderTarget(rt); r.render(s, k); r.setRenderTarget(null); m.visible = true; r.render(s, cam); }; },
    prim(k, p) { const g = new T.BufferGeometry().setFromPoints(p.points.map((q) => new T.Vector3(...q))); const col = new T.Color().setRGB(...p.color); s.add(k === 'line' ? new T.Line(g, new T.LineBasicNodeMaterial({ color: col })) : Object.assign(new T.Sprite(new T.SpriteNodeMaterial({ color: col })), { position: undefined })); },
    sprite(pos, size, color) { const q = new T.Sprite(new T.SpriteNodeMaterial({ color: new T.Color().setRGB(...color) })); q.position.set(...pos); q.scale.set(size, size, 1); s.add(q); },
    async glb(url, o2 = {}) {
      const { GLTFLoader } = await import('three/addons/loaders/GLTFLoader.js'), g = await new GLTFLoader().loadAsync(url); s.clear(); s.background = new T.Color().setRGB(.25, .3, .4); const L = new T.DirectionalLight(0xffffff, 3); L.position.set(3, 8, 5); if (!o2.empty) s.add(g.scene); s.add(L, new T.AmbientLight(0xffffff, .6));
      if (o2.clip) { const m = new T.AnimationMixer(g.scene); m.clipAction(g.animations.find((a) => a.name === o2.clip)).play(); m.update(o2.time); }
      if (o2.morph) { const ms = []; g.scene.traverse((q) => q.isMesh && ms.push(q)); for (const [i, w] of o2.morph) w.forEach((v, j) => ms[i].morphTargetInfluences[j] = v); }
      return g;
    },
    stats: () => r.info, async dispose() { s.traverse((m) => { m.geometry?.dispose(); m.material?.map?.dispose(); m.material?.dispose?.(); }); await r.dispose(); },
  });
  return e;
}
