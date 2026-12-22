// Wave 5 Lane 5A behavioral + Fake-GPU + WebGL 2 + Software + live Rust Naga 31.0.1 tests (ZERO string-grep tests).
// Covers: updateMeshVertices partial slab streaming & bounds/TDR/COW/motion prevPosBuf, GpuScene draw-list isolation,
// PointCloudDrawer, SpriteDrawer, upgraded capsule-SDF RibbonLineDrawer (>64 dynamic slots, extraBuffer, pickAt), and fallbacks.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { install, makeDevice, log, memory } from './helpers/fake-gpu.mjs';
import { webgl2Canvas } from './helpers/fake-webgl2.mjs';
import { VERTEX_STRIDE_BYTES, VERTEX_STRIDE_FLOATS } from '../src/core/index.mjs';
import { GpuScene } from '../src/gpu/gpu-scene.mjs';
import { PointCloudDrawer, SpriteDrawer, SPRITE_QUAD, POINT_CLOUD_WGSL, POINT_PICK_WGSL, SPRITE_WGSL, SPRITE_PICK_WGSL, BLEND_STATES, resolveBlendState } from '../src/gpu/point-cloud.mjs';
import { RibbonLineDrawer, RIBBON_LINE_WGSL, RIBBON_PICK_WGSL } from '../src/gpu/ribbon-lines.mjs';
import { WebGl2FallbackRenderer } from '../src/viewer/webgl2.mjs';
import { SoftwareRenderer, renderSoftware } from '../src/viewer/software.mjs';

const CAM = { eye: [0, 0, 5], target: [0, 0, 0], fovY: Math.PI / 4, near: 0.1, far: 100 };

// Load live Rust Naga 31.0.1 WASM WGSL validator when sibling gelatin-three-bridge checkout is present
const NAGA_LOADER_PATH = path.resolve(import.meta.dirname, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs');
let validateWgslSync = null;
if (fs.existsSync(NAGA_LOADER_PATH)) {
  const mod = await import(pathToFileURL(NAGA_LOADER_PATH).href);
  await mod.loadGlslBridge();
  validateWgslSync = mod.validateWgslSync;
}

function makeQuadMesh(z = 0, s = 1, extraVerts = 0) {
  const vc = 4 + extraVerts;
  const positions = new Float32Array(vc * 3);
  const normals = new Float32Array(vc * 3);
  const uvs = new Float32Array(vc * 2);
  const baseP = [-s, -s, z, s, -s, z, s, s, z, -s, s, z];
  const baseU = [0, 1, 1, 1, 1, 0, 0, 0];
  for (let i = 0; i < 4; i++) {
    positions[i * 3] = baseP[i * 3]; positions[i * 3 + 1] = baseP[i * 3 + 1]; positions[i * 3 + 2] = baseP[i * 3 + 2];
    normals[i * 3] = 0; normals[i * 3 + 1] = 0; normals[i * 3 + 2] = 1;
    uvs[i * 2] = baseU[i * 2]; uvs[i * 2 + 1] = baseU[i * 2 + 1];
  }
  for (let i = 4; i < vc; i++) {
    positions[i * 3] = i * 0.25; positions[i * 3 + 1] = 0; positions[i * 3 + 2] = z;
    normals[i * 3 + 2] = 1;
  }
  return { positions, normals, uvs, indices: new Uint16Array([0, 1, 2, 0, 2, 3]) };
}

function makeFakeGpuScene(scene, opts = {}) {
  const dev = opts.device ?? makeDevice();
  const textures = {
    attach() {},
    detach() {},
    place: () => ({ replaced: false, changed: [], baked: null }),
  };
  const layouts = {
    ms: dev.createBindGroupLayout({
      entries: [0, 1, 2, 3].map((binding) => ({ binding, visibility: GPUShaderStage.VERTEX, buffer: { type: binding === 3 ? 'uniform' : 'read-only-storage' } })),
    }),
  };
  const world = new GpuScene(scene, {
    device: dev,
    layouts,
    baker: { customLayerMap: null },
    textures,
    fieldPipes: () => null,
    startPipes: () => Promise.resolve(),
    onLinesNeeded: opts.onLinesNeeded ?? null,
    onPointsNeeded: opts.onPointsNeeded ?? null,
  });
  return { dev, world };
}

function makeMainAndPickLayouts(dev) {
  const V = GPUShaderStage.VERTEX, F = GPUShaderStage.FRAGMENT, VF = V | F;
  const bU = { buffer: { type: 'uniform' } }, bR = { buffer: { type: 'read-only-storage' } };
  const t2 = { texture: { sampleType: 'float', viewDimension: '2d' } }, tA = { texture: { sampleType: 'float', viewDimension: '2d-array' } };
  const dA = { texture: { sampleType: 'depth', viewDimension: '2d-array' } };
  const sF = { sampler: { type: 'filtering' } }, sC = { sampler: { type: 'comparison' } };
  const mk = (l) => dev.createBindGroupLayout({ entries: l.map(([visibility, sp, b], binding) => ({ binding: b ?? binding, visibility, ...sp })) });
  const mainBgl = mk([
    [VF, bU], [VF, bR], [F, tA], [F, tA], [F, tA], [F, sF], [F, dA], [F, sC],
    [F, bR], [F, bR], [F, bR], [F, t2], [F, t2], [F, sF],
    [F, tA], [F, tA], [F, tA], [F, bR], [F, bU], [F, dA],
    [F, tA, 23], [F, tA, 24], [F, bU, 25],
  ]);
  const pickBgl = mk([[VF, bU], [VF, bR], [F, tA], [F, sF], [F, tA], [F, bR]]);
  return { mainBgl, pickBgl };
}

// ============================================================================
// 1. updateMeshVertices Partial Slab Streaming & Zero Adjacent Corruption
// ============================================================================
test('1. GpuScene updateVerticesInPlace streams partial slices without corrupting adjacent meshes, supports sizes/Uint8 colors/recomputeNormals/COW/lazy prevPosBuf', async () => {
  install();
  log.errors.length = 0;
  const meshA = makeQuadMesh(-2, 1);
  const meshB = makeQuadMesh(0, 1, 4); // 8 vertices
  const meshC = makeQuadMesh(2, 1);
  const { dev, world } = makeFakeGpuScene({
    objects: [
      { id: 'a', mesh: meshA, material: { color: '#ff0000' } },
      { id: 'b', mesh: meshB, material: { color: '#00ff00' } },
      { id: 'b2', mesh: meshB, material: { color: '#00ff00' } }, // shared mesh wearer for isolate test
      { id: 'c', mesh: meshC, material: { color: '#0000ff' } },
    ],
  });
  await Promise.all(world.waits);
  world.sync();
  assert.ok((world.extraBuffer.usage & GPUBufferUsage.STORAGE) !== 0, 'extraBuffer must include GPUBufferUsage.STORAGE');

  const eA = world.records.byId.get('a').mesh;
  const eB = world.records.byId.get('b').mesh;
  const eC = world.records.byId.get('c').mesh;
  assert.equal(eB.vertices, 8);
  assert.equal(eB.users, 2);

  // Snapshot A and C slab bytes before streaming B
  const snapRange = (buf, baseV, countV, strideB) => buf.mem.slice(baseV * strideB, (baseV + countV) * strideB);
  const aVertBefore = snapRange(world.vertexBuffer, eA.baseVertex, eA.vertices, VERTEX_STRIDE_BYTES);
  const cVertBefore = snapRange(world.vertexBuffer, eC.baseVertex, eC.vertices, VERTEX_STRIDE_BYTES);
  const aExtraBefore = snapRange(world.extraBuffer, eA.baseVertex, eA.vertices, 16);
  const cExtraBefore = snapRange(world.extraBuffer, eC.baseVertex, eC.vertices, 16);
  const bHeadBefore = snapRange(world.vertexBuffer, eB.baseVertex, 2, VERTEX_STRIDE_BYTES);
  const bTailBefore = snapRange(world.vertexBuffer, eB.baseVertex + 5, 3, VERTEX_STRIDE_BYTES);

  world.bundlesDirty = false;
  world.cullDirty = false;

  // Partial slice [2..4] on B: positions + Uint8Array RGBA8 colors + sizes (attr.w)
  const patchPos = new Float32Array([10, 20, 30, 11, 21, 31, 12, 22, 32]);
  const patchColU8 = new Uint8Array([255, 128, 64, 200, 10, 20, 30, 40, 99, 88, 77, 255]);
  const patchSizes = new Float32Array([2.5, 4.0, 6.5]);
  assert.equal(world.updateVerticesInPlace('b', { pos: patchPos, col: patchColU8, sizes: patchSizes }, { startVertex: 2, vertexCount: 3 }), true);

  // Verify zero render-bundle invalidation & zero adjacent mesh corruption!
  assert.equal(world.bundlesDirty, false, 'in-place vertex streaming must NOT invalidate GPURenderBundles');
  assert.equal(world.cullDirty, true, 'position streaming must mark cullDirty');
  assert.deepEqual(snapRange(world.vertexBuffer, eA.baseVertex, eA.vertices, VERTEX_STRIDE_BYTES), aVertBefore, 'mesh A vertexBuffer bytes must be bit-for-bit untouched');
  assert.deepEqual(snapRange(world.vertexBuffer, eC.baseVertex, eC.vertices, VERTEX_STRIDE_BYTES), cVertBefore, 'mesh C vertexBuffer bytes must be bit-for-bit untouched');
  assert.deepEqual(snapRange(world.extraBuffer, eA.baseVertex, eA.vertices, 16), aExtraBefore, 'mesh A extraBuffer bytes must be bit-for-bit untouched');
  assert.deepEqual(snapRange(world.extraBuffer, eC.baseVertex, eC.vertices, 16), cExtraBefore, 'mesh C extraBuffer bytes must be bit-for-bit untouched');
  assert.deepEqual(snapRange(world.vertexBuffer, eB.baseVertex, 2, VERTEX_STRIDE_BYTES), bHeadBefore, 'mesh B untouched prefix [0..1] must stay intact');
  assert.deepEqual(snapRange(world.vertexBuffer, eB.baseVertex + 5, 3, VERTEX_STRIDE_BYTES), bTailBefore, 'mesh B untouched suffix [5..7] must stay intact');

  // Verify exact packed floats in vertexBuffer for B[2..4]
  const vF32 = new Float32Array(world.vertexBuffer.mem.buffer, world.vertexBuffer.mem.byteOffset);
  for (let i = 0; i < 3; i++) {
    const off = (eB.baseVertex + 2 + i) * VERTEX_STRIDE_FLOATS;
    assert.equal(vF32[off], patchPos[i * 3]);
    assert.equal(vF32[off + 1], patchPos[i * 3 + 1]);
    assert.equal(vF32[off + 2], patchPos[i * 3 + 2]);
    assert.equal(vF32[off + 11], patchSizes[i], 'mesh.sizes must pack into attr.w (+11)');
  }
  // Verify exact packed RGBA8 bytes in extraBuffer for B[2..4]
  for (let i = 0; i < 3; i++) {
    const off = (eB.baseVertex + 2 + i) * 16;
    assert.deepEqual([...world.extraBuffer.mem.subarray(off, off + 4)], [...patchColU8.subarray(i * 4, i * 4 + 4)]);
  }
  // CPU source-of-truth stays synced for TDR recovery
  assert.equal(meshB.positions[6], 10);
  assert.equal(meshB.sizes[4], 6.5);
  assert.equal(eB.prevPosBuf, undefined, 'prevPosBuf must NOT be allocated when motionActive is false');

  // Out-of-bounds slice must be refused and write 0 bytes into C
  const warns = [];
  const origWarn = console.warn;
  console.warn = (...a) => warns.push(a.join(' '));
  try {
    assert.equal(world.updateVerticesInPlace('b', { pos: new Float32Array(12) }, { startVertex: 6, vertexCount: 4 }), false);
    assert.equal(world.updateVerticesInPlace('b', { pos: new Float32Array(3) }, { startVertex: -1, vertexCount: 1 }), false);
  } finally {
    console.warn = origWarn;
  }
  assert.deepEqual(snapRange(world.vertexBuffer, eC.baseVertex, eC.vertices, VERTEX_STRIDE_BYTES), cVertBefore, 'OOB refusal must never corrupt adjacent mesh C');

  // recomputeNormals on tilted quad + O(1) caller bounds
  const flatQuad = new Float32Array([0, 0, 0, 1, 0, 0, 1, 0, -1, 0, 0, -1]); // lies on XZ plane, +Y normal
  assert.equal(world.updateVerticesInPlace('a', { positions: flatQuad }, { recomputeNormals: true, bounds: { min: [0, 0, -1], max: [1, 0, 0] } }), true);
  const aOff0 = eA.baseVertex * VERTEX_STRIDE_FLOATS;
  assert.ok(Math.abs(vF32[aOff0 + 3]) < 1e-5 && Math.abs(vF32[aOff0 + 4] - 1) < 1e-5 && Math.abs(vF32[aOff0 + 5]) < 1e-5, 'recomputeNormals must produce +Y unit normal');
  assert.deepEqual(eA.bounds.center, [0.5, 0, -0.5]);

  // Lazy motion prevPosBuf snapshot when motionActive: true
  const preX = meshA.positions[0], preY = meshA.positions[1], preZ = meshA.positions[2];
  assert.equal(world.updateVerticesInPlace('a', { positions: new Float32Array([5, 6, 7]) }, { startVertex: 0, vertexCount: 1, motionActive: true }), true);
  assert.ok(eA.prevPosBuf, 'prevPosBuf must allocate lazily when motionActive is true');
  const prevF32 = new Float32Array(eA.prevPosBuf.mem.buffer, eA.prevPosBuf.mem.byteOffset);
  assert.deepEqual([prevF32[0], prevF32[1], prevF32[2]], [preX, preY, preZ], 'prevPosBuf must hold pre-mutation positions');

  // Copy-on-Write isolate: true on shared meshB leaves sibling b2 untouched
  assert.equal(world.updateVerticesInPlace('b', { positions: new Float32Array([99, 99, 99]) }, { startVertex: 0, vertexCount: 1, isolate: true }), true);
  const recB = world.records.byId.get('b'), recB2 = world.records.byId.get('b2');
  assert.notEqual(recB.mesh, recB2.mesh, 'isolate: true must COW clone shared mesh');
  assert.equal(recB.mesh.source.positions[0], 99);
  assert.equal(recB2.mesh.source.positions[0], -1, 'sibling wearing shared mesh must be untouched');

  world.dispose();
  assert.equal(memory(dev).buffers, 0, 'dispose must free all buffers including lazy prevPosBuf');
  assert.deepEqual(log.errors, []);
});

// ============================================================================
// 2. GpuScene Draw-List Isolation (GPURenderBundle Fix)
// ============================================================================
test('2. GpuScene isolates lines, points, sprites, overlays, and custom blends out of lists.main while batching shared sprites', async () => {
  install();
  log.errors.length = 0;
  let linesCb = 0, pointsCb = 0;
  const { dev, world } = makeFakeGpuScene({
    objects: [
      { id: 'tri1', mesh: makeQuadMesh(0, 1), material: { color: '#888' } },
      { id: 'tri2', mesh: makeQuadMesh(1, 1), material: { color: '#999', stencil: { compare: 'equal', reference: 7 } } },
      { id: 'ln1', mesh: { positions: new Float32Array([0, 0, 0, 1, 0, 0]), indices: new Uint16Array([0, 1]), topology: 'line-list' }, material: { color: '#f00', lineWidth: 3 } },
      { id: 'ln2', mesh: { positions: new Float32Array([0, 0, 0, 1, 1, 0, 2, 0, 0]), topology: 'line-strip' }, material: { color: '#0f0' } },
      { id: 'wire', mesh: makeQuadMesh(0, 1), material: { color: '#ff0', wireframe: true } },
      { id: 'pts', mesh: { positions: new Float32Array([0, 0, 0, 1, 1, 1]), sizes: new Float32Array([2, 3]), topology: 'point-list' }, material: { color: '#0ff', pointSize: 6 } },
      { id: 'sp1', mesh: SPRITE_QUAD, pos: [0, 0, 0], material: { id: 'spMat', billboard: true, color: '#fff' } },
      { id: 'sp2', mesh: SPRITE_QUAD, pos: [2, 0, 0], material: 'spMat' },
      { id: 'addTri', mesh: makeQuadMesh(0, 0.5), material: { color: '#f80', blending: 'additive' } },
      { id: 'ovTri', mesh: makeQuadMesh(0, 0.5), material: { color: '#f0f', depthTest: false } },
      { id: 'ovLine', mesh: { positions: new Float32Array([0, 0, 0, 0, 1, 0]), topology: 'line-list' }, material: { color: '#00f', depthTest: false } },
    ],
  }, { onLinesNeeded: () => { linesCb++; }, onPointsNeeded: () => { pointsCb++; } });

  await Promise.all(world.waits);
  world.sync();
  const { lists } = world;
  assert.ok(linesCb > 0 && pointsCb > 0, 'lazy drawer callbacks must fire when lines/points/sprites exist');
  assert.equal(world.hasLines, true);
  assert.equal(world.hasPoints, true);
  assert.equal(world.hasOverlay, true);
  assert.equal(world.hasStencil, true);

  // lists.main MUST contain ONLY triangle-list meshes (tri1 + tri2), ZERO lines/points/sprites/overlays!
  assert.equal(lists.main.length, 2, `lists.main should have 2 triangle items, got ${lists.main.length}`);
  assert.equal(lists.main.some((it) => ['pLine', 'pLineStrip', 'pPoint', 'pSprite'].includes(it.pipe)), false);
  const stencilItem = lists.main.find((it) => it.r.id === 'tri2');
  assert.equal(stencilItem.noBundle, true);
  assert.equal(stencilItem.stencilRef, 7);

  // lists.lines has ln1 (promoted u32!), ln2, and wireframe
  assert.equal(lists.lines.length, 3);
  assert.equal(world.records.byId.get('ln1').mesh.indexFormat, 'uint32', 'line-list must promote u16 indices to u32');
  assert.ok(lists.lines.some((it) => it.wireframe === true));

  // lists.points has pts + 1 instanced batch for BOTH sprites (n === 2!)
  assert.equal(lists.points.length, 2);
  const spriteItem = lists.points.find((it) => it.isSprite);
  assert.ok(spriteItem, 'sprites must route to lists.points with isSprite: true');
  assert.equal(spriteItem.n, 2, 'sprites sharing a material must batch into 1 instanced draw item');

  // lists.blend has additive mesh (bypassing wboit)
  assert.equal(lists.blend.length, 1);
  assert.equal(lists.wboit.length, 0);

  // lists.overlay has depthTest: false triangle & line
  assert.equal(lists.overlay.length, 2);

  // lists.pick includes lines, wireframes, points, sprites, and sorts depthTest:false overlays last (Gate 5.3 pickAt!)
  for (const p of ['pLine', 'pLineStrip', 'pWire', 'pPoint', 'pSprite']) {
    assert.ok(lists.pick.some((it) => it.pipe === p), `lists.pick must include ${p} for pickAt()`);
  }
  const lastTwoPick = lists.pick.slice(-2);
  assert.ok(lastTwoPick.every((it) => it.r?.material?.look?.depthTest === false), 'depthTest:false overlays must sort last in lists.pick');

  // Live O(1) remove of all lines prunes empty groups cleanly from lists.lines & lists.pick
  world.remove(world.records.byId.get('ln1'));
  world.remove(world.records.byId.get('ln2'));
  world.remove(world.records.byId.get('wire'));
  assert.equal(world.lists.lines.length, 0);
  assert.equal(world.lists.pick.some((it) => it.pipe === 'pWire' || it.pipe === 'pLineStrip'), false);

  world.dispose();
  assert.equal(memory(dev).buffers, 0);
  assert.deepEqual(log.errors, []);
});

// ============================================================================
// 3. PointCloudDrawer & SpriteDrawer Execution + >64 Dynamic Slot Growth
// ============================================================================
test('3. PointCloudDrawer & SpriteDrawer execute all shapes/billboards/blends/pickAt and grow past 64 slots with 0 errors or leaks', () => {
  install();
  log.errors.length = 0;
  log.calls.length = 0;
  const dev = makeDevice();
  const { mainBgl, pickBgl } = makeMainAndPickLayouts(dev);
  const mainBg = dev.createBindGroup({ layout: mainBgl, entries: mainBgl.entries.map((e) => ({ binding: e.binding, resource: e.buffer ? { buffer: dev.createBuffer({ size: 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.STORAGE }) } : e.texture ? dev.createTexture({ size: [1, 1, e.texture.viewDimension === '2d-array' ? 1 : 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING }).createView({ dimension: e.texture.viewDimension }) : dev.createSampler() })) });
  const pickBg = dev.createBindGroup({ layout: pickBgl, entries: pickBgl.entries.map((e) => ({ binding: e.binding, resource: e.buffer ? { buffer: dev.createBuffer({ size: 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.STORAGE }) } : e.texture ? dev.createTexture({ size: [1, 1, 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING }).createView({ dimension: e.texture.viewDimension }) : dev.createSampler() })) });

  const instBuf = dev.createBuffer({ size: 1024, usage: GPUBufferUsage.STORAGE });
  const vertBuf = dev.createBuffer({ size: 4096, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX });
  const extraBuf = dev.createBuffer({ size: 2048, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX });
  const world = { instances: { buffer: instBuf }, vertexBuffer: vertBuf, extraBuffer: extraBuf };

  const ptDrawer = new PointCloudDrawer(dev, mainBgl, { pickLayout: pickBgl });
  const spDrawer = new SpriteDrawer(dev, mainBgl, { pickLayout: pickBgl });

  // Draw 80 distinct point items (> 64 initial slots) + all shapes + blends + stencil + depthTest:false in ONE command encoder
  const sdrTex = dev.createTexture({ size: [16, 16], format: 'bgra8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT });
  const hdrTex = dev.createTexture({ size: [16, 16], format: 'rgba16float', usage: GPUTextureUsage.RENDER_ATTACHMENT });
  const pickTex = dev.createTexture({ size: [16, 16], format: 'r32uint', usage: GPUTextureUsage.RENDER_ATTACHMENT });
  const depthTex = dev.createTexture({ size: [16, 16], format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT });
  const depthStencilTex = dev.createTexture({ size: [16, 16], format: 'depth24plus-stencil8', usage: GPUTextureUsage.RENDER_ATTACHMENT });
  const beginPass = (enc, colorTex, depth, stencil = false) => enc.beginRenderPass({
    colorAttachments: [{ view: colorTex.createView(), loadOp: 'clear', storeOp: 'store' }],
    depthStencilAttachment: {
      view: depth.createView(), depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store',
      ...(stencil ? { stencilClearValue: 0, stencilLoadOp: 'clear', stencilStoreOp: 'store' } : {}),
    },
  });

  const enc = dev.createCommandEncoder();
  const shapes = ['disc', 'soft', 'square', 'ring'];
  const blends = Object.keys(BLEND_STATES);
  const makePointItem = (i) => ({
    mesh: { baseVertex: i, vertices: 10, count: 10 },
    first: 0,
    n: 3,
    r: { material: { look: {}, source: { pointSize: 4 + (i % 5), pointShape: shapes[i % 4], sizeAttenuation: (i & 1) === 1, blending: blends[i % blends.length], depthTest: i !== 79 } } },
  });

  // i = 0 draws into bgra8unorm direct target
  const rpSdr = beginPass(enc, sdrTex, depthTex);
  rpSdr.setBindGroup(0, mainBg);
  assert.equal(ptDrawer.drawItem(rpSdr, makePointItem(0), 0, world, true, 'bgra8unorm', 1, null), 1);
  rpSdr.end();

  // i = 1..77 and 79 draw into rgba16float + depth32float; i = 78 draws with depth24plus-stencil8
  const rpHdr = beginPass(enc, hdrTex, depthTex);
  rpHdr.setBindGroup(0, mainBg);
  for (let i = 1; i < 80; i++) {
    if (i === 78) continue;
    assert.equal(ptDrawer.drawItem(rpHdr, makePointItem(i), i, world, false, 'rgba16float', 1, null), 1);
  }
  rpHdr.end();

  const rpStencil = beginPass(enc, hdrTex, depthStencilTex, true);
  rpStencil.setBindGroup(0, mainBg);
  assert.equal(ptDrawer.drawItem(rpStencil, makePointItem(78), 78, world, false, 'rgba16float', 1, { depthFormat: 'depth24plus-stencil8', stencil: { compare: 'always', passOp: 'replace', reference: 3 } }), 1);
  rpStencil.end();
  assert.equal(ptDrawer.slots, 128, 'PointCloudDrawer paramBuf must dynamically double 64 -> 128 without wraparound');

  // Pick pass for points (r32uint must have NO blend state!)
  const rpPick = beginPass(enc, pickTex, depthTex);
  rpPick.setBindGroup(0, pickBg);
  assert.equal(ptDrawer.drawItem(rpPick, { mesh: { baseVertex: 0, vertices: 5 }, first: 0, n: 1, r: { material: { look: {}, source: {} } } }, 80, world, false, 'r32uint', 1, { pick: true }), 1);
  const ptPickCall = log.calls.at(-1);
  assert.equal(ptPickCall.pipeline.d.fragment.targets[0].format, 'r32uint');
  assert.equal(ptPickCall.pipeline.d.fragment.targets[0].blend, undefined, 'r32uint pick pipeline must never set blend state');
  assert.deepEqual(ptPickCall.args, [30, 1, 0, 0], '5 points * 6 vertices = 30');
  rpPick.end();

  // Draw 75 distinct sprites (spherical + cylindrical + rotation + center + custom blend) in the same encoder
  const rpSp = beginPass(enc, hdrTex, depthTex);
  rpSp.setBindGroup(0, mainBg);
  for (let i = 0; i < 75; i++) {
    const item = {
      mesh: { baseVertex: 0, vertices: 4 },
      first: i % 4,
      n: 5,
      r: {
        material: {
          look: {},
          source: {
            billboard: (i & 1) ? 'cylindrical' : true,
            spriteCenter: [0.25, 0.75],
            spriteRotation: Math.PI / 4,
            sizeAttenuation: (i % 3) !== 0,
            blending: blends[i % blends.length],
            depthTest: i !== 74,
          },
        },
      },
    };
    assert.equal(spDrawer.drawItem(rpSp, item, i, world, false, 'rgba16float', 1), 1);
  }
  assert.equal(spDrawer.slots, 128, 'SpriteDrawer paramBuf must dynamically double 64 -> 128');
  const spDraw = log.calls.at(-1);
  assert.deepEqual(spDraw.args, [6, 5, 0, 74 % 4], 'SpriteDrawer must issue 6 vertices * instanceCount');
  rpSp.end();

  // Pick pass for sprites
  const rpSpPick = beginPass(enc, pickTex, depthTex);
  rpSpPick.setBindGroup(0, pickBg);
  assert.equal(spDrawer.drawItem(rpSpPick, { mesh: {}, first: 0, n: 2, r: { material: { look: {}, source: { billboard: true } } } }, 75, world, false, 'r32uint', 1, { pick: true }), 1);
  const spPick = log.calls.at(-1);
  assert.equal(spPick.pipeline.d.fragment.targets[0].format, 'r32uint');
  assert.equal(spPick.pipeline.d.fragment.targets[0].blend, undefined);
  assert.equal(spPick.pipeline.d.depthStencil.depthWriteEnabled, true, 'sprite pick pipeline must write depth when depthTest is true so closer sprites win over occluders');

  rpSpPick.end();
  // Submitting proves deferred retirement kept old paramBufs alive during the encoder!
  dev.queue.submit([enc.finish()]);
  assert.deepEqual(log.errors, [], `zero WebGPU validation errors expected, got: ${log.errors.join('; ')}`);

  // beginFrame frees retired paramBufs; destroy frees everything cleanly
  ptDrawer.beginFrame();
  spDrawer.beginFrame();
  ptDrawer.destroy();
  spDrawer.destroy();
  sdrTex.destroy(); hdrTex.destroy(); pickTex.destroy(); depthTex.destroy(); depthStencilTex.destroy();
  assert.equal(resolveBlendState('custom', { color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' } }).key.startsWith('c:one:one:add'), true);
});

// ============================================================================
// 4. Upgraded RibbonLineDrawer (>64 Slots, ExtraBuffer, Capsule SDF, Wireframe, Pick)
// ============================================================================
test('4. RibbonLineDrawer grows past 64 slots without wraparound, binds extraBuffer, supports wireframe/dash/worldUnits/pickAt', () => {
  install();
  log.errors.length = 0;
  log.calls.length = 0;
  const dev = makeDevice();
  const { mainBgl, pickBgl } = makeMainAndPickLayouts(dev);
  const mainBg = dev.createBindGroup({ layout: mainBgl, entries: mainBgl.entries.map((e) => ({ binding: e.binding, resource: e.buffer ? { buffer: dev.createBuffer({ size: 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.STORAGE }) } : e.texture ? dev.createTexture({ size: [1, 1, 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING }).createView({ dimension: e.texture.viewDimension }) : dev.createSampler() })) });
  const pickBg = dev.createBindGroup({ layout: pickBgl, entries: pickBgl.entries.map((e) => ({ binding: e.binding, resource: e.buffer ? { buffer: dev.createBuffer({ size: 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.STORAGE }) } : e.texture ? dev.createTexture({ size: [1, 1, 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING }).createView({ dimension: e.texture.viewDimension }) : dev.createSampler() })) });

  const instBuf = dev.createBuffer({ size: 1024, usage: GPUBufferUsage.STORAGE });
  const vertBuf = dev.createBuffer({ size: 4096, usage: GPUBufferUsage.STORAGE });
  const idxBuf = dev.createBuffer({ size: 4096, usage: GPUBufferUsage.STORAGE });
  const extraBuf = dev.createBuffer({ size: 2048, usage: GPUBufferUsage.STORAGE });
  const world = { instances: { buffer: instBuf }, vertexBuffer: vertBuf, indexBuffer: idxBuf, extraBuffer: extraBuf };

  const drawer = new RibbonLineDrawer(dev, mainBgl, { pickLayout: pickBgl });
  const hdrTex = dev.createTexture({ size: [16, 16], format: 'rgba16float', usage: GPUTextureUsage.RENDER_ATTACHMENT });
  const pickTex = dev.createTexture({ size: [16, 16], format: 'r32uint', usage: GPUTextureUsage.RENDER_ATTACHMENT });
  const depthTex = dev.createTexture({ size: [16, 16], format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT });
  const enc = dev.createCommandEncoder();
  const rp = enc.beginRenderPass({
    colorAttachments: [{ view: hdrTex.createView(), loadOp: 'clear', storeOp: 'store' }],
    depthStencilAttachment: { view: depthTex.createView(), depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' },
  });
  rp.setBindGroup(0, mainBg);

  for (let i = 0; i < 80; i++) {
    const isStrip = (i & 1) === 1;
    const item = {
      pipe: isStrip ? 'pLineStrip' : 'pLine',
      mesh: { firstIndex: i * 4, count: 6, baseVertex: i * 2 },
      first: 0,
      n: 1,
      r: { material: { look: {}, source: { lineWidth: 1.5 + (i % 6), lineWorldUnits: i === 70, lineDash: i === 71 ? [8, 4] : null, blending: i === 72 ? 'additive' : 'normal', depthTest: i !== 73 } } },
    };
    assert.equal(drawer.drawItem(rp, item, i, world, false, 1.75, 'rgba16float', 1), 1);
  }
  assert.equal(drawer.slots, 128, 'RibbonLineDrawer must grow 64 -> 128 without wrapping slot 64 onto slot 0');
  // Verify slot 71 in current paramBuf carries dash flags (bit 3 = 8) & dash/gap floats (8, 4)
  const u32 = new Uint32Array(drawer.paramBuf.mem.buffer, 71 * 256, 8);
  const f32 = new Float32Array(drawer.paramBuf.mem.buffer, 71 * 256, 8);
  assert.ok((u32[3] & 8) !== 0, 'dashed line slot must set bit 3');
  assert.equal(f32[5], 8);
  assert.equal(f32[6], 4);
  // Verify extraBuffer is bound at binding 4
  const lastDraw = log.calls.at(-1);
  assert.equal(lastDraw.groups[1].entries.find((e) => e.binding === 4).resource.buffer, extraBuf);

  // Wireframe index override + pickAt pass
  assert.equal(drawer.drawItem(rp, { pipe: 'pLine', wireframe: true, wireFirstIndex: 12, wireCount: 8, mesh: { firstIndex: 0, count: 6, baseVertex: 0 }, first: 0, n: 1 }, 80, world, false, 1.25, 'rgba16float', 1), 1);
  assert.deepEqual(log.calls.at(-1).args, [24, 1, 0, 0], 'wireframe 8 indices = 4 edges * 6 vertices = 24');
  rp.end();

  const rpPick = enc.beginRenderPass({
    colorAttachments: [{ view: pickTex.createView(), loadOp: 'clear', storeOp: 'store' }],
    depthStencilAttachment: { view: depthTex.createView(), depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' },
  });
  rpPick.setBindGroup(0, pickBg);
  assert.equal(drawer.drawItem(rpPick, { pipe: 'pLine', mesh: { firstIndex: 0, count: 4, baseVertex: 0 }, first: 0, n: 1 }, 81, world, false, 2, 'r32uint', 1, { pick: true }), 1);
  assert.equal(log.calls.at(-1).pipeline.d.fragment.targets[0].format, 'r32uint');
  assert.equal(log.calls.at(-1).pipeline.d.fragment.targets[0].blend, undefined);
  rpPick.end();

  dev.queue.submit([enc.finish()]);
  assert.deepEqual(log.errors, [], `zero WebGPU validation errors expected, got: ${log.errors.join('; ')}`);

  drawer.beginFrame();
  drawer.destroy();
  hdrTex.destroy(); pickTex.destroy(); depthTex.destroy();
  instBuf.destroy(); vertBuf.destroy(); idxBuf.destroy(); extraBuf.destroy();
});

// ============================================================================
// 5. WebGL 2 Fallback Parity (bufferSubData Streaming, Points, Sprites, Blend/Overlay)
// ============================================================================
test('5. WebGL 2 fallback executes bufferSubData updateMeshVertices, drawPoints, addSprite, and additive/overlay states cleanly', async () => {
  const c = webgl2Canvas(160, 120);
  const r = new WebGl2FallbackRenderer(c, { shadows: false });
  await r.init();
  const quad = makeQuadMesh(0, 1);
  r.setScene({ objects: [{ id: 'box', mesh: quad, material: { color: '#4488cc' } }] });

  // Stream partial slice via updateMeshVertices -> verify gl.bufferSubData updates VBO bytes in place!
  const gmBefore = r._s.mesh.get(quad);
  const vboBefore = gmBefore.vbo;
  assert.equal(r.updateMeshVertices('box', { positions: new Float32Array([2.5, 3.5, 4.5]), colors: new Uint8Array([255, 0, 128, 255]) }, { startVertex: 1, vertexCount: 1 }), true);
  assert.equal(r._s.mesh.get(quad).vbo, vboBefore, 'WebGL 2 updateMeshVertices must reuse VBO via gl.bufferSubData');
  const f32 = new Float32Array(vboBefore.mem.buffer, vboBefore.mem.byteOffset);
  assert.deepEqual([f32[VERTEX_STRIDE_FLOATS], f32[VERTEX_STRIDE_FLOATS + 1], f32[VERTEX_STRIDE_FLOATS + 2]], [2.5, 3.5, 4.5]);

  // drawPoints & addSprite helpers
  const ptId = r.drawPoints('cloud', new Float32Array([0, 0, 0, 1, 0, 0]), { size: 9, shape: 'ring', colors: new Uint8Array([255, 0, 0, 255, 0, 255, 0, 255]), sizes: new Float32Array([1, 2]), blending: 'additive' });
  assert.equal(ptId, 'cloud');
  const spId = r.addSprite('bill', { pos: [0, 0, 1], scale: [1.5, 1.5], cylindrical: true, rotation: 0.5, center: [0.5, 0], depthTest: false });
  assert.equal(spId, 'bill');

  c.gl.calls.length = 0;
  assert.equal(r.render(CAM, 0), true);
  assert.deepEqual(c.gl.errors, [], `zero WebGL 2 errors expected, got: ${c.gl.errors.join('; ')}`);
  // Verify point draw uploaded PT uniform with pointSize=9, shape=3 (ring) & additive blend
  const ptCall = c.gl.calls.find((call) => call.uniforms.get('PT')?.[2] > 0.5);
  assert.ok(ptCall, 'WebGL 2 must issue draw for point cloud with PT uniform set');
  assert.equal(ptCall.uniforms.get('PT')[0], 9);
  assert.equal(ptCall.uniforms.get('PT')[1], 3);
  assert.equal(ptCall.state.blend, 'SRC_ALPHA,ONE');

  r.dispose();
  assert.equal(c.gl.live.size, 0, 'WebGL 2 dispose must leave 0 live GL objects');
});

// ============================================================================
// 6. Software Fallback Parity (Streaming Pixels, Points, Sprites, Overlay)
// ============================================================================
test('6. Software renderer reflects updateMeshVertices in pixels and draws points, billboard sprites, and depthTest:false overlays', async () => {
  const sr = new SoftwareRenderer(null, { softwareMaxDim: 80 });
  await sr.init();
  sr.resize(64, 64);

  // 6a. Vertex streaming moves a triangle from left half to right half -> pickIds follow!
  const tri = { positions: new Float32Array([-2, -1, 0, -0.5, -1, 0, -1.25, 1, 0]), indices: new Uint16Array([0, 1, 2]) };
  sr.setScene({ objects: [{ id: 'tri', mesh: tri, material: { color: '#ff2222', unlit: true, doubleSided: true } }] });
  sr.render(CAM, 0);
  const hitLeftBefore = sr.frame.pickIds[32 * 64 + 16];
  const hitRightBefore = sr.frame.pickIds[32 * 64 + 48];
  assert.ok(hitLeftBefore > 0 && hitRightBefore === 0, 'before streaming, triangle covers left half only');

  assert.equal(sr.updateMeshVertices('tri', { positions: new Float32Array([0.5, -1, 0, 2, -1, 0, 1.25, 1, 0]) }), true);
  sr.render(CAM, 0);
  assert.equal(sr.frame.pickIds[32 * 64 + 16], 0, 'after streaming right, left pixel must be clear');
  assert.ok(sr.frame.pickIds[32 * 64 + 48] > 0, 'after streaming right, right pixel must hit streamed triangle');

  // 6b. Point cloud + billboard sprite + depthTest:false overlay behind an opaque wall!
  const wall = makeQuadMesh(1.5, 4); // occludes everything at z <= 1.5
  sr.setScene({ objects: [{ id: 'wall', mesh: wall, material: { color: '#111111', unlit: true } }] });
  assert.equal(sr.drawPoints('pt', new Float32Array([0, 0, 0]), { size: 16, shape: 'disc', color: '#00ff00', depthTest: false }), 'pt');
  assert.equal(sr.addSprite('sp', { pos: [0, 0, 2.5], scale: 1.5, color: '#ff00ff', cylindrical: true }), 'sp');
  const out = renderSoftware(sr.scene, CAM, { width: 64, height: 64 });
  const centerPick = out.pickIds[32 * 64 + 32];
  const ptPickId = sr._world.records.byId.get('pt').pickId;
  assert.equal(centerPick, ptPickId, 'depthTest:false point overlay behind wall must still render and win pickId at center');
  sr.dispose();
});

// ============================================================================
// 7. Live Rust Naga 31.0.1 Validation of All 6 New/Upgraded WGSL Shaders
// ============================================================================
test('7. Live Rust Naga 31.0.1 validates POINT_CLOUD, POINT_PICK, SPRITE, SPRITE_PICK, RIBBON_LINE, RIBBON_PICK WGSL with 0 errors', (t) => {
  if (!validateWgslSync) {
    t.skip('Sibling gelatin-three-bridge Naga 31.0.1 WASM validator not present');
    return;
  }
  const shaders = [
    ['POINT_CLOUD_WGSL', POINT_CLOUD_WGSL],
    ['POINT_PICK_WGSL', POINT_PICK_WGSL],
    ['SPRITE_WGSL', SPRITE_WGSL],
    ['SPRITE_PICK_WGSL', SPRITE_PICK_WGSL],
    ['RIBBON_LINE_WGSL', RIBBON_LINE_WGSL],
    ['RIBBON_PICK_WGSL', RIBBON_PICK_WGSL],
  ];
  for (const [name, code] of shaders) {
    const storageBufs = (code.match(/\bvar\s*<\s*storage\b/g) || []).length;
    const sampledTex = (code.match(/\bvar\s+\w+\s*:\s*texture_(?!storage)/g) || []).length;
    assert.ok(storageBufs <= 8, `${name}: storage buffers ${storageBufs} > 8`);
    assert.ok(sampledTex <= 16, `${name}: sampled textures ${sampledTex} > 16`);
    const res = validateWgslSync(code);
    assert.equal(res.ok, true, `Naga 31.0.1 failed on ${name}:\n${res.error || JSON.stringify(res)}`);
  }
});
