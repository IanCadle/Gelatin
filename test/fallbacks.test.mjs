// The shared shader text and the two backends that stand in for WebGPU: WebGL 2 and software.
import test from 'node:test';
import assert from 'node:assert/strict';
import { COMMON_WGSL, PBR_MESH_WGSL, SHADOW_SCATTER_RANGE_WGSL, SSAO_GEN_WGSL, PBR_SHADING_INCLUDE_WGSL, buildCustomFieldPbrWgsl } from '../src/gpu/shaders.mjs';
import { createScene, defineMaterial, geom, packCompactScatter } from '../src/index.mjs';
import { BUILTIN_TEXTURES, resolveTextureLayer, normalizeEnvironment } from '../src/core/index.mjs';
import { compileField } from '../src/field/index.mjs';
import { MATERIAL_TEXTURE_LAYERS } from '../src/gpu/pbr-baker.mjs';
import * as software from '../src/viewer/software.mjs';
import { WebGl2FallbackRenderer } from '../src/viewer/webgl2.mjs';
import { OrbitCameraController, resolveBounds } from '../src/viewer/camera.mjs';
import { shadowSphere, sunAreas } from '../src/gpu/sun-shadow.mjs';

/** Run `fn` and return its result with every console warning it printed. */
function warnings(fn) {
  const list = [], real = console.warn;
  console.warn = (...a) => list.push(a.join(' '));
  try { return { result: fn(), list }; } finally { console.warn = real; }
}

test('shader: a surface seen from close up, or scaled down to millimetres, keeps its own normal', () => {
  const smallest = Number(COMMON_WGSL.match(/fn safeNormalize\([^}]*d>([0-9.e-]+)\)/)[1]);
  const step = 2 * Math.tan(25 * Math.PI / 180) * 0.1 / 1080; // metres between two pixels, 10 cm away on a 1080p screen
  assert.ok((step * step) ** 2 > smallest, 'ambient occlusion rebuilds the normal from two pixel steps');
  assert.ok((0.001 * 0.001) ** 2 > smallest, 'xNrm scales a normal by the product of two axis scales');
  assert.ok((step * step) ** 2 > Number(PBR_SHADING_INCLUDE_WGSL.match(/fn cotF\([^}]*max\(t2,([0-9.e-]+)\)/)[1]), 'tangents for normal maps');
});

test('shader: contact shading starts at the surface itself, with no fixed offset', () => {
  assert.match(SSAO_GEN_WGSL, /let h=max\(sh,0\.0\)/);
  assert.doesNotMatch(SSAO_GEN_WGSL, /\bsh-0/);
});

test('shader: no built-in moss or shoreline, and no texture named after one building', () => {
  assert.doesNotMatch(PBR_MESH_WGSL, /anisoParams\.[zw]/);
  assert.equal(Object.hasOwn(MATERIAL_TEXTURE_LAYERS, 'lighthouse'), false);
});

test('shader: the shadow of scattered instances can stop where the instances stop', () => {
  assert.match(SHADOW_SCATTER_RANGE_WGSL, /@binding\(1\)var<uniform>u_cull:CU/);
  assert.match(SHADOW_SCATTER_RANGE_WGSL, /if\(u_cull\.cam\.w>0\.0&&distance\(/);
});

test('shader: emissiveIntensity also scales the glow of a field material', () => {
  const c = compileField((f) => ({ color: [1, 1, 1], emissive: [1, 0, 0] }));
  assert.match(buildCustomFieldPbrWgsl(c.wgsl, 'mesh', { uniforms: c.uniforms, ast: c.ast }), /max\(fo\.emissive,vec3f\(0\.0\)\)\*mt\.emissiveStrength\.w/);
});

test('a graph decides its own clearcoat, also when the material was sampled where it is higher', () => {
  const dryRock = { ...defineMaterial((f) => ({ color: [0.1, 0.1, 0.1], roughness: 0.9, clearcoat: f.pos.x.mul(0) }), { clearcoatRoughness: 0.05 }), clearcoat: 1 };
  const g = dryRock.fieldGraph, shader = (code) => code.match(/shadePbrSurface\(pv.*/)[0];
  assert.doesNotMatch(shader(buildCustomFieldPbrWgsl(g.wgsl, 'mesh', { uniforms: g.uniforms, ast: g.ast })), /metalClearcoat\.y/);
  const brightest = (material) => {
    const sc = createScene('studio');
    sc.add('rock', geom.sphere(1), material);
    const { rgba, pickIds } = software.renderSoftware(sc, looking(), { width: W, height: H });
    return Math.max(...[...pickIds].map((id, i) => (id === sc.objects[0].pickId ? rgba[i * 4] : 0)));
  };
  assert.equal(brightest(dryRock), brightest({ ...dryRock, clearcoat: 0 }));
});

test('textures: one table gives the layer, the names and the average look', () => {
  BUILTIN_TEXTURES.forEach((t, layer) => {
    for (const name of t.names) {
      assert.equal(resolveTextureLayer(name), layer);
      assert.equal(resolveTextureLayer(name.toUpperCase()), layer);
      assert.equal(MATERIAL_TEXTURE_LAYERS[name], layer);
    }
  });
  assert.equal(resolveTextureLayer('mine', new Map([['mine', 12]])), 12);
  for (const none of [null, '', 'none', 'solid']) assert.equal(resolveTextureLayer(none), -1);
  const { result, list } = warnings(() => resolveTextureLayer('bassalt'));
  assert.equal(result, -1);
  assert.match(list.join(), /Unknown texture "bassalt".*Did you mean "basalt"/);
});

test('shader: one function moves and wraps UVs, and a clamped texture never shows its opposite edge', () => {
  const copies = [PBR_MESH_WGSL, SHADOW_SCATTER_RANGE_WGSL].map((code) => code.match(/fn wrap1\([\s\S]*?\nfn matUv\([^\n]*/)[0]);
  assert.equal(new Set(copies).size, 1);
  // The sampler repeats, so reading exactly at 1.0 blends the last pixel with the first.
  assert.match(copies[0], /return clamp\(v,h,1\.0-h\)/);
});

// --- both fallbacks ---

const W = 64, H = 48;
const looking = (eye = [0, 0, 4], target = [0, 0, 0], far = 100) => new OrbitCameraController({ eye, target, fovDeg: 45, far }).getCameraState(W / H);

/** A WebGL 2 context that draws nothing and keeps what it was told: every draw with its uniforms, vertex array and buffers. */
function fakeCanvas() {
  const draws = [], calls = [], canvas = { width: W, height: H, listeners: {}, addEventListener(name, fn) { this.listeners[name] = fn; }, removeEventListener() {} };
  let program, vao = null, arrayBuffer, n = 0;
  const own = {
    createShader: () => ({}), shaderSource: (s, text) => { s.text = text; }, attachShader: (p, s) => { p.text = (p.text ?? '') + s.text; }, createProgram: () => ({ values: {} }),
    getProgramParameter: (p, what) => {
      if (what !== 'ACTIVE_UNIFORMS') return true;
      p.names = [...p.text.matchAll(/uniform \w+ ([^;]+);/g)].flatMap((m) => m[1].replace(/\[\d+\]/g, '').split(','));
      return p.names.length;
    },
    getActiveUniform: (p, i) => ({ name: p.names[i] }), getUniformLocation: (p, name) => ({ p, name }), useProgram: (p) => { program = p; },
    createBuffer: () => ({ id: ++n }), createVertexArray: () => ({ id: ++n, at: {}, off: {} }), createTexture: () => ({ id: ++n }), bindVertexArray: (v) => { vao = v; },
    bindBuffer: (target, b) => { if (target === 'ARRAY_BUFFER') arrayBuffer = b; }, bufferData: (target, data) => { if (target === 'ARRAY_BUFFER') arrayBuffer.data = data.slice(); },
    bufferSubData: (target, _, data) => { arrayBuffer.data = data.slice(); }, vertexAttribPointer: (at, _sz, _t, _n, _s, off = 0) => { vao.at[at] = arrayBuffer; vao.off[at] = off; }, isContextLost: () => false,
    getExtension: () => null, drawElements: () => draws.push({ program, vao, ...program.values }),
    drawElementsInstanced: (_m, _c, _t, _o, count = 0) => draws.push({ program, vao, instanced: true, count, batchOff: vao?.off?.[4] ?? 0, batchData: vao?.at?.[4]?.data, ...program.values }),
  };
  canvas.getContext = () => new Proxy({}, {
    get: (_, key) => {
      if (/^uniform/.test(key)) return (at, ...v) => { if (at) at.p.values[at.name] = v.length === 1 ? v[0] : /Matrix/.test(key) ? v[1] : v; };
      if (/^[A-Z0-9_]+$/.test(key)) return key;
      return (...a) => { calls.push([key, ...a]); return own[key]?.(...a); };
    },
  });
  return Object.assign(canvas, { draws, calls });
}

/** True when a recorded WebGL 2 draw call (individual or auto-instanced) covers `o`. */
function drawMatches(d, o) {
  if (d.pid === o.pickId) return true;
  if (!d.instanced || d.pid !== 0 || !d.batchData) return false;
  const p = o.transform?.pos ?? (o.matrix?.length === 16 ? [o.matrix[12], o.matrix[13], o.matrix[14]] : [0, 0, 0]);
  const base = d.batchOff >> 2;
  for (let i = 0; i < d.count; i++) {
    const k = base + i * 16;
    if (Math.abs(d.batchData[k + 12] - p[0]) < 1e-4 && Math.abs(d.batchData[k + 13] - p[1]) < 1e-4 && Math.abs(d.batchData[k + 14] - p[2]) < 1e-4) return true;
  }
  return false;
}

/** Both fallbacks showing a scene. `colours()` tells the material colour each object was drawn with. */
async function both(make, each) {
  for (const backend of ['webgl2', 'software']) {
    const canvas = backend === 'webgl2' ? fakeCanvas() : null, scene = make(), camera = looking();
    const r = canvas ? new WebGl2FallbackRenderer(canvas, {}) : new software.SoftwareRenderer();
    await r.init(canvas);
    r.resize(W, H);
    r.setAOVMode('albedo');
    r.setScene(scene);
    const colours = () => {
      const seen = {};
      if (canvas) canvas.draws.length = 0;
      r.render(camera, 0);
      for (const o of scene.objects) {
        if (canvas) {
          const d = canvas.draws.find((x) => drawMatches(x, o));
          if (d) seen[o.id] = Array.from(d.M.slice(0, 3), (v) => Number(v.toFixed(2)));
        } else {
          const i = r.frame.pickIds.indexOf(o.pickId);
          if (i >= 0) seen[o.id] = [0, 1, 2].map((k) => { const s = r.frame.rgba[i * 4 + k] / 255; return Number((s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4).toFixed(2)); });
        }
      }
      return seen;
    };
    await each({ backend, r, scene, canvas, camera, colours });
    r.dispose();
  }
}

const RED = [1, 0, 0], GREEN = [0, 1, 0], BLUE = [0, 0, 1];
function twins() {
  const sc = createScene('studio'), mesh = geom.bevelBox(1, 1, 1);
  const paint = sc.addMaterial({ id: 'paint', color: RED });
  sc.add('left', mesh, paint, { pos: [-0.8, 0, 0] });
  sc.add('right', mesh, paint, { pos: [0.8, 0, 0] });
  return sc;
}

test('fallbacks: a material id changes every object that wears it, an object id only that object', () => both(twins, ({ r, colours }) => {
  assert.deepEqual(colours(), { left: RED, right: RED });
  assert.equal(r.updateMaterial('paint', { color: GREEN }), true);
  assert.deepEqual(colours(), { left: GREEN, right: GREEN });
  assert.equal(r.updateMaterial('right', { color: BLUE }), true);
  assert.deepEqual(colours(), { left: GREEN, right: BLUE });
  r.updateMaterial('paint', { color: RED });
  assert.deepEqual(colours(), { left: RED, right: BLUE }, 'the copy is on its own from then on');
}));

test('fallbacks: a number is the pick id of an object, never a place in a list', () => both(twins, ({ r, scene, colours }) => {
  assert.equal(r.setVisible(scene.objects[1].pickId, false), true);
  assert.deepEqual(colours(), { left: RED });
  assert.deepEqual([r.setVisible(0, false), r.updateTransform(1, { pos: [9, 9, 9] }), r.removeObject(0)], [false, false, false]);
  assert.equal(scene.objects.length, 2);
}));

test('fallbacks: adding, moving, reshaping and removing an object all show', () => both(twins, ({ r, scene, colours, canvas }) => {
  const extra = { id: 'extra', mesh: geom.sphere(0.4), material: { color: BLUE }, transform: { pos: [0, 1, 0] }, pickId: 77 };
  assert.equal(r.addObject(extra), true);
  assert.deepEqual(colours().extra, BLUE);
  r.updateTransform('extra', { pos: [0, 0.5, 0] });
  assert.deepEqual(colours().extra, BLUE);
  if (canvas) assert.equal(canvas.draws.find((d) => d.pid === 77).W[13], 0.5);
  r.updateTransform('extra', { pos: [0, 100, 0] });
  assert.equal(colours().extra, undefined);
  assert.equal(r.setMesh('left', geom.sphere(0.5)), true);
  assert.equal(r.removeObject('extra'), true);
  assert.deepEqual(Object.keys(colours()), ['left', 'right']);
  assert.equal(scene.objects.length, 2);
  const { list } = warnings(() => r.updateTransform(canvas ? 'lefft' : 'leftt', { pos: [0, 0, 0] })); // each warning is printed once
  assert.match(list.join(), /Unknown object "lef+t+".*Did you mean "left"/);
}));

test('fallbacks: say once what they leave out, whether it comes with the scene or later', () => both(() => createScene('studio'), async ({ backend, r }) => {
  const title = backend === 'webgl2' ? 'WebGL 2' : 'software', sc = twins();
  sc.materials[0].normalTexture = { rgba: new Uint8Array(4), width: 1, height: 1 };
  sc.addLight({ type: 'point', pos: [0, 1, 0] });
  const hdri = { width: 2, height: 1, data: new Float32Array(8).fill(1) };
  const { list } = warnings(() => { r.setScene(sc); r.setScene(sc); r.updateMaterial('paint', { triplanar: true }); r.setHDRI(hdri); r.setTAA(true); r.setEnvironment({ bloomStrength: 0.4 }); });
  await r.whenHdriReady?.();
  const expected = backend === 'webgl2' ? ['triplanar', 'taa', 'bloomStrength'] : ['normalTexture', 'lights', 'triplanar', 'hdri', 'taa', 'bloomStrength'];
  for (const name of expected) assert.equal(list.filter((m) => m.includes(title) && m.includes(`"${name}"`)).length, 1, name);
  assert.equal(list.length, expected.length, list.join('\n'));
}));

test('fallbacks: an unknown AOV name is refused, with the list', () => both(twins, ({ r }) => {
  r.setAOVMode('PICKID');
  assert.equal(r.aovMode, 'pickId');
  const { list } = warnings(() => r.setAOVMode('normals' + r.backend));
  assert.equal(r.aovMode, 'pickId');
  assert.match(list.join(), /beauty, albedo, normal/);
}));

test('fallbacks: a colour texture that cannot be shown is named, and the object is still drawn', () => both(twins, ({ backend, r, scene, colours }) => {
  const ktx2 = Uint8Array.of(0xab, 0x4b, 0x54, 0x58, 0x20, 0x32, 0x30, 0xbb, 0x0d, 0x0a, 0x1a, 0x0a);
  for (const [i, baseColorTexture] of [{ index: 40 + backend.length }, ktx2].entries()) scene.objects[i].material = scene.materials[scene.addMaterial({ ...scene.materials[0], id: `bad ${i}`, baseColorTexture })];
  const { list } = warnings(() => { r.setScene(scene); colours(); });
  assert.match(list.join('\n'), /texture of "left" cannot be shown.*the scene has no texture/);
  assert.match(list.join('\n'), /texture of "right" cannot be shown.*KTX2/);
  assert.deepEqual(colours(), { left: RED, right: RED });
}));

test('fallbacks: whenTexturesReady() loads pictures before anything is drawn, and getLoadErrors() lists those that failed', () => both(twins, async ({ backend, r, scene }) => {
  const real = [globalThis.fetch, globalThis.createImageBitmap, globalThis.OffscreenCanvas], warn = console.warn, asked = [];
  console.warn = () => {};
  globalThis.createImageBitmap = async () => ({ width: 2, height: 2 });
  globalThis.fetch = async (url) => { asked.push(url); return { ok: !url.startsWith('gone'), status: 404, blob: async () => ({}) }; };
  globalThis.OffscreenCanvas = class { getContext() { return { drawImage() {}, getImageData: () => ({ data: new Uint8ClampedArray(16).fill(128) }) }; } };
  try {
    scene.addMaterial({ id: 'b', name: 'label', baseColorTexture: `gone-${backend}.png` });
    Object.assign(scene.objects[1], { material: scene.materials[1], materialIndex: 1 });
    scene.materials[0].baseColorTexture = `ok-${backend}.png`;
    r.setScene(scene);
    await r.whenTexturesReady();
    assert.deepEqual(asked.sort(), [`gone-${backend}.png`, `ok-${backend}.png`]);
    const [error, ...more] = r.getLoadErrors();
    assert.deepEqual([error.materialId, error.slot, error.url, more], ['label', 'baseColorTexture', `gone-${backend}.png`, []]);
    assert.match(error.error, /HTTP 404/);
    r.setScene(createScene('studio'));
    assert.deepEqual(r.getLoadErrors(), [], 'another scene starts without errors');
  } finally { [globalThis.fetch, globalThis.createImageBitmap, globalThis.OffscreenCanvas] = real; console.warn = warn; }
}));

// --- WebGL 2 ---

test('webgl2: the sun shadow covers the wide area of the WebGPU renderer, for a near and a far camera and a set range', async () => {
  const sc = twins();
  sc.add('far', sc.objects[0].mesh, 0, { pos: [400, 0, 0] });
  const { r, canvas } = await webgl2(sc);
  for (const [eye, range] of [[[0, 0, 4], 0], [[0, 90, 160], 0], [[0, 0, 4], 12]]) {
    const camera = looking(eye, [0, 0, 0], 500);
    r.setEnvironment({ shadowRange: range });
    canvas.draws.length = 0;
    r.render(camera, 0);
    const wide = sunAreas(shadowSphere({ lo: [-1.3, -0.5, -0.5], hi: [400.5, 0.5, 0.5] }), camera.eye, camera.target, range)[1], LM = canvas.draws.at(-1).LM;
    // The length of a row of the matrix is one over the half width of the map.
    assert.ok(Math.abs(1 / Math.hypot(LM[0], LM[4], LM[8]) - wide.radius) < wide.radius * 1e-3, `${eye}, ${range}`);
    for (const x of [0, wide.radius * 0.5, wide.radius * 3]) {
      const p = [wide.center[0] + x, wide.center[1], wide.center[2]], at = [0, 1].map((k) => LM[k] * p[0] + LM[k + 4] * p[1] + LM[k + 8] * p[2] + LM[k + 12]);
      assert.equal(r.isInShadowRange(p), Math.hypot(...at) < 0.95, `${x} m from the middle, for ${eye}, ${range}`);
    }
  }
});

test('webgl2: a mesh changed in place and given again shows its new shape on everything that wears it', async () => {
  const sc = twins(), { mesh } = sc.objects[0], { canvas, r, camera, drawn } = await webgl2(sc);
  mesh.positions.fill(0.25);
  assert.equal(r.setMesh('left', mesh), true);
  canvas.draws.length = 0;
  r.render(camera, 0);
  for (const id of ['left', 'right']) assert.equal(drawn(id).at(-1).vao.at[0].data[0], 0.25, id);
});

async function webgl2(scene, time = 0, camera = looking()) {
  const canvas = fakeCanvas(), r = new WebGl2FallbackRenderer(canvas, {});
  await r.init(canvas);
  r.setScene(scene);
  r.render(camera, time);
  return { canvas, r, camera, drawn: (id) => { const o = scene.objects.concat(scene.scatterLayers).find((x) => x.id === id); return canvas.draws.filter((d) => drawMatches(d, o)); } };
}

test('webgl2: morphing one object leaves the others that share its mesh alone', async () => {
  const sc = twins(), { mesh } = sc.objects[0];
  mesh.morphTargets = [{ positions: new Float32Array(mesh.positions.length).fill(1) }];
  const { canvas, r, camera, drawn } = await webgl2(sc), before = drawn('right').at(-1).vao.at[0].data.slice();
  assert.equal(r.updateMorphWeights('left', [0.5]), true);
  canvas.draws.length = 0;
  r.render(camera, 0);
  assert.deepEqual(drawn('right').at(-1).vao.at[0].data, before);
  assert.ok(Math.abs(drawn('left').at(-1).vao.at[0].data[0] - before[0] - 0.5) < 1e-6);
});

test('webgl2: receiveShadow: false and maxDistance reach the shaders that use them', async () => {
  const sc = twins();
  sc.objects[0].receiveShadow = false;
  sc.addScatter('grass', geom.bevelBox(0.1, 1, 0.1), 0, packCompactScatter([{ pos: [0, 0, 0] }]), 1, { maxDistance: 12 });
  const { drawn } = await webgl2(sc);
  assert.equal(drawn('left').at(-1).shaded, 0);
  assert.equal(drawn('right').at(-1).shaded, 1);
  const passes = drawn('grass');
  assert.equal(passes.length, 2, 'the shadow pass and the picture');
  for (const pass of passes) { assert.equal(pass.far[0], 12); assert.match(pass.program.text, /distance\(o-scatterOrigin,E\[0\]\.xyz\)/); assert.match(pass.program.text, /reach>far\.x/); }
});

test('webgl2: a skin may have any number of joints', async () => {
  const sc = twins(), joints = 100, { mesh } = sc.objects[0], count = mesh.positions.length / 3;
  sc.objects[0].mesh = { ...mesh, joints: new Uint16Array(count * 4).fill(99), weights: new Float32Array(count * 4).fill(0.25) };
  sc.objects[0].skinIndex = 0;
  sc.skins = [{ jointMatrices: new Float32Array(joints * 16) }];
  const { canvas, r, drawn } = await webgl2(sc);
  assert.equal(drawn('left').at(-1).joints, joints);
  assert.equal(drawn('right').at(-1).joints, 0);
  assert.ok(canvas.calls.some(([name, , , format, width]) => name === 'texImage2D' && format === 'RGBA32F' && width === joints * 4));
  assert.equal(r.updateSkinMatrices('left', new Float32Array(joints * 16)), true);
});

test('webgl2: the UV transform, the wrapping and the second UV set are applied', async () => {
  const sc = twins(), texture = { rgba: new Uint8Array(4), width: 1, height: 1, texCoord: 1 };
  sc.objects[0].mesh = { ...sc.objects[0].mesh, uvs1: new Float32Array(sc.objects[0].mesh.uvs.length).fill(0.25) };
  Object.assign(sc.materials[0], { baseColorTexture: texture, uvOffset: [0.5, 0.25], uvScale: [2, 3], uvRotation: Math.PI / 2, wrapS: 'mirror', wrapT: 'clamp' });
  const { canvas, drawn } = await webgl2(sc), d = drawn('left').at(-1);
  assert.deepEqual([...d.M.slice(32, 38)].map((v) => Number(v.toFixed(3))), [0.5, 0.25, 2, 3, 0, 1]);
  assert.deepEqual([...d.M.slice(40, 42)], [1, 1], 'textured, second set');
  assert.equal(d.vao.at[9].data[0], 0.25);
  assert.ok(canvas.calls.some((c) => c[0] === 'texParameteri' && c[2] === 'TEXTURE_WRAP_S' && c[3] === 'MIRRORED_REPEAT'));
  assert.ok(canvas.calls.some((c) => c[0] === 'texParameteri' && c[2] === 'TEXTURE_WRAP_T' && c[3] === 'CLAMP_TO_EDGE'));
});

test('webgl2: a picture that arrives late is shown, and one that does not arrive is reported', async () => {
  const sc = twins(), real = [globalThis.fetch, globalThis.createImageBitmap], log = [], warn = console.warn;
  console.warn = (m) => log.push(m);
  globalThis.createImageBitmap = async () => ({ width: 2, height: 2 });
  globalThis.fetch = async (url) => ({ ok: url === 'ok.png', status: 404, blob: async () => ({}) });
  try {
    sc.objects[0].material = sc.materials[sc.addMaterial({ id: 'a', baseColorTexture: 'ok.png' })]; sc.objects[0].materialIndex = 1;
    sc.objects[1].material = sc.materials[sc.addMaterial({ id: 'b', baseColorTexture: 'gone.png' })]; sc.objects[1].materialIndex = 2;
    const { canvas, r, camera, drawn } = await webgl2(sc);
    assert.equal(drawn('left').at(-1).M[40], 0);
    await r.whenTexturesReady();
    canvas.draws.length = 0;
    r.render(camera, 0);
    assert.equal(drawn('left').at(-1).M[40], 1);
    assert.equal(drawn('right').at(-1).M[40], 0);
    assert.match(log.join(), /texture of "right" cannot be shown.*HTTP 404 for gone\.png/);
  } finally { [globalThis.fetch, globalThis.createImageBitmap] = real; console.warn = warn; }
});

test('webgl2: live edits survive a lost context, and nothing that was deleted is drawn', async () => {
  const sc = twins(), { canvas, r, drawn } = await webgl2(sc);
  r.updateMaterial('left', { color: BLUE });
  r.setMesh('right', geom.sphere(0.3));
  assert.ok(canvas.calls.some(([name]) => name === 'deleteVertexArray') === false, 'the old mesh is still worn by the other object');
  canvas.listeners.webglcontextlost({ preventDefault() {} });
  assert.equal(r.render(r._camera, 0), false);
  assert.equal(r.getTelemetry().deviceLost, true);
  canvas.draws.length = 0;
  canvas.listeners.webglcontextrestored();
  assert.deepEqual([...drawn('left').at(-1).M.slice(0, 3)], BLUE);
  assert.equal(drawn('right').length, 2);
});

test('webgl2: a field shader that does not compile falls back to the plain colour, with a warning', async () => {
  const sc = createScene('studio'), canvas = fakeCanvas(), get = canvas.getContext;
  sc.add('ball', geom.sphere(1), defineMaterial((f) => ({ color: f.mix([1, 0, 0], [0, 1, 0], f.noise(f.pos)) })));
  canvas.getContext = () => { const gl = get(); return new Proxy(gl, { get: (t, key) => (key === 'getProgramParameter' ? (p, what) => (what === 'LINK_STATUS' ? !p.text.includes('g4_eval_material(G4') : gl[key](p, what)) : key === 'getShaderInfoLog' ? () => 'syntax error' : gl[key]) }); };
  const r = new WebGl2FallbackRenderer(canvas, {});
  await r.init(canvas);
  const { list } = warnings(() => { r.setScene(sc); r.render(looking(), 0); r.render(looking(), 1); });
  assert.equal(list.filter((m) => /does not compile on WebGL 2.*plain colour/.test(m.replace(/\n/g, ' '))).length, 1);
  assert.ok(canvas.draws.some((d) => d.pid === sc.objects[0].pickId && !d.program.text.includes('g4_eval_material(G4')));
});

// --- software ---

/** The average colour of an object, without its outline. */
function average({ rgba, pickIds, width }, pickId) {
  const sum = [0, 0, 0];
  let n = 0;
  for (let i = width + 1; i < pickIds.length - width - 1; i++) {
    if (![0, 1, -1, width, -width].every((d) => pickIds[i + d] === pickId)) continue;
    for (let k = 0; k < 3; k++) sum[k] += rgba[i * 4 + k];
    n++;
  }
  return sum.map((v) => Math.round(v / n));
}

test('software: draws the same colours as WebGPU', () => {
  // Averages read back from the WebGPU backend for this scene, camera and size.
  const webgpu = {
    outdoor: { red: [192, 109, 101], gold: [142, 143, 125], coat: [102, 128, 174], unlit: [151, 174, 134], wax: [184, 167, 156], glass: [162, 169, 176] },
    studio: { red: [216, 135, 123], gold: [165, 153, 129], coat: [144, 166, 204], unlit: [151, 174, 134], wax: [212, 196, 184], glass: [202, 206, 206] },
  };
  const balls = {
    red: { color: [0.7, 0.08, 0.05], roughness: 0.5 }, gold: { color: [1, 0.7, 0.3], metallic: 1, roughness: 0.25 },
    coat: { color: [0.05, 0.15, 0.5], roughness: 0.6, clearcoat: 1, clearcoatRoughness: 0.05 }, brushed: { color: [0.8, 0.8, 0.82], metallic: 1, roughness: 0.35 },
    glow: { color: [0.05, 0.05, 0.05], emissive: [0.2, 1, 0.5], emissiveIntensity: 2 }, unlit: { color: [0.3, 0.5, 0.2], unlit: true },
    wax: { color: [0.8, 0.5, 0.35], roughness: 0.5, sss: 0.6 }, glass: { layer: 'glass', color: [0.8, 0.95, 1], transmission: 1, roughness: 0.05, thickness: 0.4, ior: 1.5 },
  };
  for (const [preset, expected] of Object.entries(webgpu)) {
    const sc = createScene({ preset, cloudCoverage: 0 }), mesh = geom.sphere(0.5, 32, 24);
    sc.add('floor', geom.plane(30, 30), { color: [0.4, 0.4, 0.4], roughness: 0.9 });
    Object.entries(balls).forEach(([id, m], i) => sc.add(id, mesh, m, { pos: [(i % 4) * 1.3 - 1.95, 0.5, i < 4 ? -0.8 : 0.8] }));
    const camera = new OrbitCameraController({ eye: [0, 3.2, 5.2], target: [0, 0.4, 0], fovDeg: 45, near: 0.05, far: 500 });
    const picture = software.renderSoftware(sc, camera, { width: 300, height: 190, time: 1 });
    for (const [id, colour] of Object.entries(expected)) {
      const got = average(picture, sc.objects.find((o) => o.id === id).pickId);
      assert.ok(colour.every((v, k) => Math.abs(v - got[k]) <= 2), `${preset} ${id}: ${got} instead of ${colour}`);
    }
  }
});

test('software: the UV transform, the wrapping and the second UV set move a texture', () => {
  const texture = { rgba: Uint8Array.of(255, 0, 0, 255, 0, 255, 0, 255), width: 2, height: 1, srgb: false }; // left half red, right half green
  const at = (material, change = (m) => m) => {
    const sc = createScene('studio');
    sc.add('card', change({ ...geom.plane(2, 2) }), { baseColorTexture: texture, color: [1, 1, 1], ...material });
    const { rgba } = software.renderSoftware(sc, { eye: [0, 3, 0.001], target: [0, 0, 0] }, { width: 40, height: 40, aov: 'albedo' });
    return [12, 28].map((x) => (rgba[(20 * 40 + x) * 4] > 128 ? 'red' : 'green'));
  };
  assert.deepEqual(at({}), ['red', 'green']);
  assert.deepEqual(at({ uvOffset: [0.5, 0] }), ['green', 'red']);
  assert.deepEqual(at({ uvOffset: [0.5, 0], wrapS: 'clamp' }), ['green', 'green']);
  assert.deepEqual(at({ uvOffset: [1, 0], wrapS: 'mirror' }), ['green', 'red']);
  assert.deepEqual(at({ uvRotation: Math.PI }), ['green', 'red']);
  assert.deepEqual(at({ baseColorTexture: { ...texture, texCoord: 1 } }, (m) => ({ ...m, uvs1: Float32Array.from(m.uvs, (v) => 1 - v) })), ['green', 'red']);
});

test('software: scattered copies stop at maxDistance, and their own material wins', () => {
  const sc = createScene('studio'), own = (sc.addMaterial({}), sc.addMaterial({ id: 'own', color: BLUE }));
  sc.addScatter('posts', geom.bevelBox(0.5, 0.5, 0.5), { color: RED }, packCompactScatter([{ pos: [-1, 0, 0] }, { pos: [1, 0, 0], materialId: own }, { pos: [0, 0, -40] }]), 3, { maxDistance: 10 });
  const picture = software.renderSoftware(sc, looking(), { width: W, height: H, aov: 'albedo' }), colourAt = (x) => [0, 1, 2].map((k) => Math.round(picture.rgba[(24 * W + x) * 4 + k] / 255));
  assert.deepEqual(colourAt(17), RED);
  assert.deepEqual(colourAt(46), BLUE);
  assert.equal(picture.pickIds[24 * W + 32], 0);
});

test('software: glass is what a click hits, at its own distance, and does not hide what is behind it', async () => {
  const sc = createScene('studio'), r = new software.SoftwareRenderer();
  sc.add('wall', geom.bevelBox(4, 4, 0.2), { color: RED }, { pos: [0, 0, -2] });
  sc.add('pane', geom.bevelBox(1, 1, 0.2, 0.01), { layer: 'glass', transmission: 1 });
  await r.init();
  r.setScene(sc);
  r.render(looking(), 0);
  const hit = await r.pickAt(160, 120);
  assert.equal(hit.id, 'pane');
  const i = (120 * 320 + 160) * 4;
  assert.ok(Math.abs(r.frame.depth[i / 4] - 3.9) < 0.01, `${r.frame.depth[i / 4]} m away`);
  assert.ok(r.frame.rgba[i] > r.frame.rgba[i + 1] * 1.3, 'the red wall shows through');
});

test('software: an environment that was read before is read the same way again', () => {
  for (const preset of ['outdoor', 'studio', 'night']) {
    const once = normalizeEnvironment({ preset, sunAzimuth: 20 }), { result, list } = warnings(() => normalizeEnvironment(once, normalizeEnvironment('dusk')));
    const rounded = (env) => JSON.parse(JSON.stringify(env, (_, v) => (typeof v === 'number' ? Number(v.toFixed(9)) : v)));
    assert.deepEqual(rounded(result), rounded(once));
    assert.deepEqual(list, []);
  }
});

test('camera: a scene of scattered things only is framed around them', () => {
  const sc = createScene('studio');
  sc.addScatter('trees', geom.bevelBox(1, 2, 1), { color: GREEN }, packCompactScatter([{ pos: [10, 1, 0] }, { pos: [20, 1, 0], scale: 2 }]), 2);
  const b = resolveBounds(sc);
  assert.ok(Math.abs(b.min[0] - 9.5) < 1e-3 && Math.abs(b.max[0] - 21) < 1e-3 && Math.abs(b.max[1] - 3) < 1e-3, JSON.stringify(b));
  sc.addScatter('sea', geom.plane(500, 500), { layer: 'water' }, [{ pos: [0, 0, 0] }], 1);
  assert.equal(resolveBounds(sc, { excludeWater: true }).radius, b.radius);
});

test('fallbacks: moving 10,000 objects does not read the whole list for each', () => both(() => createScene('studio'), ({ backend, r }) => {
  const sc = createScene('studio'), mesh = geom.bevelBox(1, 1, 1);
  for (let i = 0; i < 10000; i++) sc.add(`o${i}`, mesh, i ? 0 : {}, { pos: [i, 0, 0] });
  r.setScene(sc);
  let best = Infinity;
  for (let n = 0; n < 6; n++) { const start = performance.now(); for (const o of sc.objects) r.updateTransform(o.id, { pos: [n, 0, 0] }); best = Math.min(best, performance.now() - start); }
  assert.ok(best < 500, `${backend}: ${best.toFixed(1)} ms`); // 1,800 ms and more when each move reads the list
}));
