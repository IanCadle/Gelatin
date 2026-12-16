// Wave 6 Lane 6A behavioral + Fake-GPU + Sim BVH + live Rust Naga 31.0.1 tests (ZERO string-grep tests).
// Covers: B1 Live Video & Dynamic Canvas Textures (Path A zero-copy + Path B in-place PBR atlas streaming, 0 rebuilds,
// frame dedup, TDR recovery), B3 Dedicated UV2 Lightmap alongside emissiveTexture + Multi-Material Sub-Mesh Groups on
// shared vertex slab, and B2 Scene-Wide renderOrder + 32-bit layerMask (GpuScene, pickLayerMasks, InstanceCuller, Sim BVH).
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { install, makeDevice, log, memory } from './helpers/fake-gpu.mjs';
import { normalizeMaterial, TEXTURE_SLOTS, MATERIAL_KEYS, RENDER_INSTANCE_BYTES } from '../src/core/index.mjs';
import { resolveExternalTexSource, pictureSize } from '../src/gpu/texture-source.mjs';
import { MaterialTextures } from '../src/gpu/material-textures.mjs';
import { packMaterialExt, MAT_EXT_FLOATS } from '../src/gpu/material-pack.mjs';
import { LiveTextureManager, createLiveTextureManager, uploadSliceInPlace, updateAtlasLayer, VIDEO_RESIZE_MIP_WGSL } from '../src/gpu/video-textures.mjs';
import { GpuScene } from '../src/gpu/gpu-scene.mjs';
import { InstanceCuller } from '../src/gpu/cull-instances.mjs';
import { createSpatialWorld } from '../src/sim/index.mjs';
import { castOne, HIT } from '../src/sim/casts.mjs';

// Load live Rust Naga 31.0.1 WASM WGSL validator when sibling gelatin-three-bridge checkout is present.
const NAGA_LOADER_PATH = path.resolve(import.meta.dirname, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs');
let validateWgslSync = null;
if (fs.existsSync(NAGA_LOADER_PATH)) {
  const mod = await import(pathToFileURL(NAGA_LOADER_PATH).href);
  await mod.loadGlslBridge();
  validateWgslSync = mod.validateWgslSync;
}

function makeFakeVideo(w = 320, h = 240, readyState = 4) {
  const cbs = new Map();
  let nextId = 1;
  class FakeHTMLVideoElement {
    constructor() {
      this.tagName = 'VIDEO';
      this.videoWidth = w;
      this.videoHeight = h;
      this.readyState = readyState;
      this.currentTime = 0;
    }
    requestVideoFrameCallback(cb) {
      const id = nextId++;
      cbs.set(id, cb);
      return id;
    }
    cancelVideoFrameCallback(id) { cbs.delete(id); }
    _fireFrame(t) {
      this.currentTime = t;
      const list = [...cbs.entries()];
      cbs.clear();
      for (const [, cb] of list) cb(t * 1000, { mediaTime: t });
    }
  }
  globalThis.HTMLVideoElement = FakeHTMLVideoElement;
  return new FakeHTMLVideoElement();
}

function makeFakeCanvas(w = 64, h = 64) {
  class FakeHTMLCanvasElement {
    constructor() {
      this.tagName = 'CANVAS';
      this.width = w;
      this.height = h;
      this.data = new Uint8Array(w * h * 4).fill(200);
    }
  }
  globalThis.HTMLCanvasElement = FakeHTMLCanvasElement;
  return new FakeHTMLCanvasElement();
}

function makeFakeVideoFrame(w = 128, h = 72) {
  class FakeVideoFrame {
    constructor() {
      this.displayWidth = w;
      this.displayHeight = h;
      this.codedWidth = w;
      this.codedHeight = h;
      this.closed = false;
    }
    close() { this.closed = true; }
  }
  globalThis.VideoFrame = FakeVideoFrame;
  return new FakeVideoFrame();
}

function makeQuadMesh(z = 0, s = 1, groups = null) {
  const positions = new Float32Array([
    -s, -s, z,  s, -s, z,  s, s, z,  -s, s, z,
    -s, -s, z + 0.5,  s, -s, z + 0.5,  s, s, z + 0.5,  -s, s, z + 0.5,
  ]);
  const normals = new Float32Array([
    0, 0, 1,  0, 0, 1,  0, 0, 1,  0, 0, 1,
    0, 0, 1,  0, 0, 1,  0, 0, 1,  0, 0, 1,
  ]);
  const uvs = new Float32Array([
    0, 1, 1, 1, 1, 0, 0, 0,
    0, 1, 1, 1, 1, 0, 0, 0,
  ]);
  const uv1 = new Float32Array(uvs);
  const indices = new Uint16Array([0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]);
  return { positions, normals, uvs, uv1, indices, ...(groups ? { groups } : null) };
}

function makeFakeGpuScene(scene, opts = {}) {
  const dev = opts.device ?? makeDevice();
  const textures = opts.textures ?? {
    attach() {},
    detach() {},
    place: () => ({ replaced: false, changed: [], baked: null }),
  };
  const layouts = {
    ms: dev.createBindGroupLayout({
      entries: [0, 1, 2, 3].map((binding) => ({
        binding,
        visibility: GPUShaderStage.VERTEX,
        buffer: { type: binding === 3 ? 'uniform' : 'read-only-storage' },
      })),
    }),
  };
  const world = new GpuScene(scene, {
    device: dev,
    layouts,
    baker: { customLayerMap: null, layerCount: 0, size: 64 },
    textures,
    fieldPipes: () => null,
    startPipes: () => Promise.resolve(),
  });
  return { dev, world };
}

function makeFakeBaker(dev) {
  return {
    layerCount: 0,
    size: 64,
    customLayerMap: null,
    async ensureLayers() {},
  };
}

// ============================================================================
// 1. B1 — Live Video & Dynamic Canvas Textures (Path A + Path B, 0 rebuilds, TDR)
// ============================================================================
test('1. B1 Live Video & Dynamic Canvas: texture-source resolution, Path A importExternalTexture + fallback, frame dedup, Path B 0-rebuild atlas streaming, TDR recover', async () => {
  install();
  log.errors.length = 0;

  // 1a. texture-source resolves unloaded 0x0 video, ready video, VideoFrame, and { source, dynamic, flipY }
  const unloadedVid = makeFakeVideo(0, 0, 0);
  const srcUnloaded = resolveExternalTexSource(unloadedVid, null);
  assert.ok(srcUnloaded, 'unloaded 0x0 HTMLVideoElement must resolve instead of failing');
  assert.equal(srcUnloaded.isVideo, true);
  assert.equal(srcUnloaded.dynamic, true);

  const vid = makeFakeVideo(320, 240, 4);
  const srcVid = resolveExternalTexSource({ source: vid, dynamic: true, flipY: true }, null);
  assert.equal(srcVid.bitmap, vid);
  assert.equal(srcVid.width, 320);
  assert.equal(srcVid.height, 240);
  assert.equal(srcVid.dynamic, true);
  assert.equal(srcVid.flipY, true);
  assert.deepEqual(pictureSize(vid), [320, 240]);

  const vf = makeFakeVideoFrame(128, 72);
  const srcVf = resolveExternalTexSource(vf, null);
  assert.equal(srcVf.isVideo, true);
  assert.deepEqual(pictureSize(vf), [128, 72]);

  // 1b. Path A: LiveTextureManager.createExternalTexture zero-copy + fallback + dedup + mipmaps
  const dev = makeDevice();
  let importCalls = 0;
  let importShouldThrow = false;
  dev.importExternalTexture = ({ source }) => {
    importCalls++;
    if (importShouldThrow) throw new Error('importExternalTexture unsupported');
    return { kind: 'external-texture', source, id: importCalls };
  };
  const mgr = createLiveTextureManager(dev);
  assert.equal(mgr.count, 0);
  assert.equal(mgr.tick(null), 0, 'tick() is 0-work when count === 0');

  const h = mgr.createExternalTexture(vid, { autoUpdate: true, flipY: true });
  assert.equal(mgr.count, 1);
  assert.equal(h.isExternal, true);
  const ext1 = h.getExternalTexture(dev);
  assert.equal(ext1.isExternal, true);
  assert.equal(ext1.resource.kind, 'external-texture');
  assert.equal(ext1.resource.source, vid);
  assert.equal(importCalls, 1);

  // Graceful fallback when importExternalTexture throws OR video not ready
  importShouldThrow = true;
  const fb1 = h.getExternalTexture(dev);
  assert.equal(fb1.isExternal, false, 'falls back cleanly to texture_2d view when importExternalTexture throws');
  assert.equal(fb1.resource.kind, 'view');
  importShouldThrow = false;
  vid.readyState = 1;
  const fbPaused = h.getExternalTexture(dev);
  assert.equal(fbPaused.isExternal, false, 'falls back to texture_2d view while video readyState < 2');
  assert.equal(fbPaused.resource.kind, 'view');
  vid.readyState = 4;

  // Frame deduplication: paused video (same currentTime, no rvfc) does 0 uploads in tick()
  assert.equal(mgr.tick(null), 0, 'paused video must perform 0 uploads on tick()');
  // Firing requestVideoFrameCallback marks dirty -> 1 upload, then 0 on next tick
  vid._fireFrame(0.033);
  assert.equal(mgr.tick(null), 1, 'advancing video frame triggers exactly 1 upload');
  assert.equal(mgr.tick(null), 0, 'subsequent tick at same mediaTime triggers 0 uploads');
  // Non-square mipmapped Path A handle (320x240) generates compute mip chain with 0 Fake-GPU errors
  const hMip = mgr.createExternalTexture(vid, { mipmaps: true, srgb: true });
  assert.equal(hMip.isExternal, false, 'mipmaps: true forces texture_2d fallback path');
  assert.ok(hMip.texture.content.has('0/1'), 'non-square mip level 1 was generated');
  assert.equal(log.errors.length, 0, `Fake-GPU errors: ${log.errors.join('; ')}`);

  // 1c. Path B: MaterialTextures in-place PBR atlas streaming with ZERO atlas rebuilds!
  const canvas = makeFakeCanvas(64, 64);
  let readyCalls = 0;
  const texSys = new MaterialTextures(dev, makeFakeBaker(dev), { onReady: () => { readyCalls++; } });
  const mat = { label: 'screen', look: normalizeMaterial({ id: 'screen', baseColorTexture: { source: canvas, dynamic: true } }), textures: null, oldTextures: null, images: null };
  texSys.attach(mat, null);
  // First place triggers lazy import of pbr-baker.mjs
  texSys.place([mat]);
  await texSys.ready;
  // Second place builds atlas ONCE
  texSys.place([mat]);
  assert.equal(texSys.rebuildCount, 1, 'initial atlas build count must be 1');
  assert.ok(texSys.arrays?.albedoArray, 'albedo 2D-array atlas exists');
  const firstAtlasId = texSys.arrays.albedoArray.id;

  // Register and stream 5 canvas updates via updateTexture / updateTextureLayer -> rebuildCount MUST stay 1!
  mgr.registerAtlas(mat.textures, 'baseColor', mat.textures.baseColor, 0, { autoUpdate: 'manual' });
  for (let i = 0; i < 5; i++) {
    canvas.data.fill((i + 1) * 40);
    const ok = mgr.updateTexture(canvas, 'baseColor', { textures: texSys });
    assert.equal(ok, true, `in-place update #${i} succeeded`);
  }
  assert.equal(texSys.rebuildCount, 1, 'in-place live canvas streaming MUST cause 0 atlas rebuilds');
  assert.equal(texSys.arrays.albedoArray.id, firstAtlasId, 'underlying atlas GPU texture must not be recreated');

  // Direct updateAtlasLayer with non-matching size (32x32 RGBA into 64x64 atlas) runs compute resize+mip cleanly
  const rgbaSmall = { rgba: new Uint8Array(32 * 32 * 4).fill(180), width: 32, height: 32 };
  const matSmall = { label: 'small', look: normalizeMaterial({ id: 'small', baseColorTexture: rgbaSmall }), textures: null, oldTextures: null, images: null };
  texSys.attach(matSmall, null);
  texSys.place([mat, matSmall]);
  const rebuildBefore = texSys.rebuildCount;
  assert.equal(updateAtlasLayer(texSys, rgbaSmall.rgba, { slot: 'baseColor' }), true);
  assert.equal(texSys.rebuildCount, rebuildBefore, 'RGBA compute resize+mip update causes 0 rebuilds');

  // 1d. TDR Recovery + Clean Dispose
  const dev2 = makeDevice();
  mgr.recover(dev2);
  assert.equal(mgr.device, dev2);
  assert.ok(h.texture.live === dev2.live, 'handle fallback texture recreated on recovered device');
  const liveBeforeDestroy = memory(dev2).textures;
  assert.ok(liveBeforeDestroy >= 2);
  mgr.destroy();
  assert.equal(mgr.count, 0);
  assert.equal(memory(dev2).textures, 0, 'mgr.destroy() frees all live fallback textures on dev2');
  texSys.dispose();
  assert.equal(log.errors.length, 0, `Fake-GPU errors: ${log.errors.join('; ')}`);
});

// ============================================================================
// 2. B3 — Dedicated UV2 Lightmap Alongside emissiveTexture & MaterialExt Packing
// ============================================================================
test('2. B3 Dedicated UV2 Lightmap: TEXTURE_SLOTS compatibility, size=3 alongside emissiveTexture, packMaterialExt disjoint layout, GpuScene LIGHTMAP trait', async () => {
  install();
  log.errors.length = 0;

  // 2a. TEXTURE_SLOTS indices 0..12 preserved; lightmapTexture at index 13
  assert.equal(TEXTURE_SLOTS.indexOf('baseColorTexture'), 0);
  assert.equal(TEXTURE_SLOTS.indexOf('emissiveTexture'), 4);
  assert.equal(TEXTURE_SLOTS.indexOf('transmissionTexture'), 5);
  assert.equal(TEXTURE_SLOTS.indexOf('iridescenceThicknessTexture'), 12);
  assert.equal(TEXTURE_SLOTS.indexOf('lightmapTexture'), 13);
  for (const k of ['lightmapTexture', 'lightmapIntensity', 'lightmapTexCoord', 'lightmapReplacesAmbient', 'lightmapUvOffset', 'lightmapUvScale', 'lightmapUvRotation']) {
    assert.ok(MATERIAL_KEYS.has(k), `MATERIAL_KEYS includes ${k}`);
  }

  // 2b. normalizeMaterial defaults & validation
  const issues = [];
  const lmRgba = { rgba: new Uint8Array(64 * 64 * 4).fill(210), width: 64, height: 64 };
  const emRgba = { rgba: new Uint8Array(64 * 64 * 4).fill(90), width: 64, height: 64 };
  const bcRgba = { rgba: new Uint8Array(64 * 64 * 4).fill(255), width: 64, height: 64 };
  const normBoth = normalizeMaterial({
    id: 'room-wall',
    baseColorTexture: bcRgba,
    emissiveTexture: emRgba,
    lightmapTexture: lmRgba,
    lightmapIntensity: 2.5,
    lightmapReplacesAmbient: true,
    lightmapUvOffset: [0.25, 0.5],
    lightmapUvScale: [0.5, 0.25],
    lightmapUvRotation: 0.75,
    spriteCenter: [0.2, 0.8],
    spriteRotation: 1.2,
    sheenColor: [0.9, 0.4, 0.1],
    sheenRoughness: 0.35,
    iridescence: 0.6,
  }, (e) => issues.push(e));
  assert.equal(issues.length, 0, `unexpected normalizeMaterial issues: ${JSON.stringify(issues)}`);
  assert.equal(normBoth.lightmapIntensity, 2.5);
  assert.equal(normBoth.lightmapTexCoord, 1, 'lightmapTexCoord defaults to UV1 (1)');
  assert.equal(normBoth.lightmapReplacesAmbient, true);
  assert.deepEqual(normBoth.lightmapUvOffset, [0.25, 0.5]);
  assert.deepEqual(normBoth.lightmapUvScale, [0.5, 0.25]);
  assert.equal(normBoth.lightmapUvRotation, 0.75);

  const normLmOnlyUv0 = normalizeMaterial({
    id: 'floor',
    lightmapTexture: { ...lmRgba, texCoord: 0 },
    lightmapIntensity: 1.4,
  });
  assert.equal(normLmOnlyUv0.lightmapTexCoord, 0, 'inherits texCoord: 0 from lightmapTexture ref');

  // 2c. MaterialTextures allocates size=3 (lightmapOffset=2) for emissive+lightmap, size=2 (lightmapOffset=1) for lightmap-only
  const dev = makeDevice();
  const texSys = new MaterialTextures(dev, makeFakeBaker(dev), { onReady() {} });
  const mBoth = { label: 'room-wall', look: normBoth, textures: null, oldTextures: null, images: null };
  const mLmOnly = { label: 'floor', look: normLmOnlyUv0, textures: null, oldTextures: null, images: null };
  texSys.attach(mBoth, null);
  texSys.attach(mLmOnly, null);
  assert.equal(mBoth.textures.size, 3, 'emissive + lightmap MUST allocate 3 slices (0=albedo, 1=emissive, 2=lightmap)');
  assert.equal(mBoth.textures.lightmapOffset, 2);
  assert.equal(mLmOnly.textures.size, 2, 'lightmap-only MUST allocate 2 slices (0=albedo, 1=lightmap)');
  assert.equal(mLmOnly.textures.lightmapOffset, 1);

  texSys.place([mBoth, mLmOnly]);
  await texSys.ready;
  texSys.place([mBoth, mLmOnly]);
  await texSys.ready;
  texSys.place([mBoth, mLmOnly]);

  assert.equal(mBoth.images.lightmapOffset, 2);
  assert.equal(mLmOnly.images.lightmapOffset, 1);
  // Confirm lightmap slice was actually uploaded into albedoArray at baseLayer + lightmapOffset
  const bothLmSliceKey = `${mBoth.images.layer + 2}/0`;
  const onlyLmSliceKey = `${mLmOnly.images.layer + 1}/0`;
  assert.ok(texSys.arrays.albedoArray.content.has(bothLmSliceKey), `emissive+lightmap uploaded slice ${bothLmSliceKey}`);
  assert.ok(texSys.arrays.albedoArray.content.has(onlyLmSliceKey), `lightmap-only uploaded slice ${onlyLmSliceKey}`);

  // 2d. packMaterialExt disjoint packing vs Wave 5 Sprite (o+22..23, 30) & Sheen/Iridescence (o+48..55)
  const ext = new Float32Array(MAT_EXT_FLOATS * 2);
  packMaterialExt(normBoth, ext, 0, { images: mBoth.images });
  assert.ok(Math.abs(ext[14] - 2.5) < 1e-5, 'o+14 packs lightmapIntensity');
  assert.equal(ext[15], 2 | 0 | 8, 'o+15 packs lmFlags: lmOff=2, uv1 (bit2=0), replacesAmbient (bit3=8) -> 10');
  assert.ok(Math.abs(ext[31] - 0.75) < 1e-5, 'o+31 packs lightmapUvRotation');
  assert.ok(Math.abs(ext[38] - 0.25) < 1e-5 && Math.abs(ext[39] - 0.5) < 1e-5, 'o+38..39 packs lmUvOffset');
  assert.ok(Math.abs(ext[46] - 0.5) < 1e-5 && Math.abs(ext[47] - 0.25) < 1e-5, 'o+46..47 packs lmUvScale');
  // Verify Wave 5 Sprite slots and Sheen/Iridescence slots are UNCLOBBERED!
  assert.ok(Math.abs(ext[22] - 0.2) < 1e-5 && Math.abs(ext[23] - 0.8) < 1e-5, 'Wave 5 spriteCenter o+22..23 preserved');
  assert.ok(Math.abs(ext[30] - 1.2) < 1e-5, 'Wave 5 spriteRotation o+30 preserved');
  assert.ok(Math.abs(ext[48] - 0.9) < 1e-5 && Math.abs(ext[51] - 0.35) < 1e-5 && Math.abs(ext[52] - 0.6) < 1e-5, 'sheen/iridescence o+48..55 preserved');

  packMaterialExt(normLmOnlyUv0, ext, MAT_EXT_FLOATS, { images: mLmOnly.images });
  assert.equal(ext[MAT_EXT_FLOATS + 15], 1 | 4, 'lmOff=1 + texCoord=0 (bit2=4) -> 5');

  // 2e. GpuScene sets LIGHTMAP trait bit when lightmapTexture present, leaves 0 when absent
  const { world: wNoLm } = makeFakeGpuScene({ objects: [{ id: 'plain', mesh: makeQuadMesh(), material: { color: [1, 1, 1] } }] });
  wNoLm.sync();
  const { world: wLm } = makeFakeGpuScene({ objects: [{ id: 'lit', mesh: makeQuadMesh(), material: { color: [1, 1, 1], lightmapTexture: lmRgba } }] });
  wLm.sync();
  assert.equal((wNoLm.traits & (1 << 19)), 0, 'un-lightmapped scene leaves LIGHTMAP trait 0');
  assert.notEqual((wLm.traits & (1 << 19)), 0, 'lightmapped scene sets LIGHTMAP trait bit');

  texSys.dispose();
  wNoLm.dispose();
  wLm.dispose();
  assert.equal(log.errors.length, 0, `Fake-GPU errors: ${log.errors.join('; ')}`);
});

// ============================================================================
// 3. B3 — Multi-Material Sub-Mesh Groups on Shared Vertex Slab + Atomic Edits
// ============================================================================
test('3. B3 Multi-Material Sub-Mesh Groups: 1 shared MeshEntry (0 vertex/index duplication), distinct material slots, atomic move/show/updateVertices/remove', async () => {
  install();
  log.errors.length = 0;

  const mesh = makeQuadMesh(0, 1, [
    { start: 0, count: 6, materialIndex: 0 },
    { start: 6, count: 6, materialIndex: 1 },
  ]);
  const matRed = { id: 'red', color: [1, 0, 0] };
  const matBlue = { id: 'blue', color: [0, 0, 1] };
  const scene = {
    objects: [
      { id: 'car', mesh, material: [matRed, matBlue], transform: { pos: [1, 2, 3] } },
      {
        id: 'door',
        mesh: makeQuadMesh(1, 0.5),
        material: matRed,
        groups: [
          { firstIndex: 0, count: 6, material: matRed },
          { firstIndex: 6, count: 6, material: matBlue },
        ],
      },
    ],
  };

  const { dev, world } = makeFakeGpuScene(scene);
  await Promise.all(world.waits);
  world.sync();

  // Only 2 MeshEntries total (1 for car, 1 for door) — ZERO vertex/index buffer duplication for the 4 sub-mesh groups!
  assert.equal(world.meshes.size, 2, 'sub-mesh groups share ONE MeshEntry per mesh with 0 vertex/index duplication');
  const carRec = world.records.byId.get('car');
  assert.equal(carRec.isGroupParent, true);
  assert.equal(carRec.subRecords.length, 2);

  // Verify draw items in lists.main have distinct material slots, exact slice firstIndex/count, shared baseVertex & pickId
  const carItems = world.lists.main.filter((it) => it.r.id === 'car');
  assert.equal(carItems.length, 2, 'car emits 2 draw items (1 per material group)');
  const [it0, it1] = carItems.sort((a, b) => a.mesh.firstIndex - b.mesh.firstIndex);
  assert.equal(it0.mesh.baseVertex, carRec.mesh.baseVertex);
  assert.equal(it1.mesh.baseVertex, carRec.mesh.baseVertex);
  assert.equal(it0.mesh.firstIndex, carRec.mesh.firstIndex + 0);
  assert.equal(it1.mesh.firstIndex, carRec.mesh.firstIndex + 6);
  assert.equal(it0.mesh.count, 6);
  assert.equal(it1.mesh.count, 6);
  assert.notEqual(it0.r.material.slot, it1.r.material.slot, 'each sub-mesh group binds its own material slot');
  assert.equal(it0.r.pickId, carRec.pickId);
  assert.equal(it1.r.pickId, carRec.pickId);

  // Atomic move() updates BOTH sub-records' instance slots in world.instances.f32
  const INST = RENDER_INSTANCE_BYTES / 4;
  world.move(carRec, { pos: [10, 20, 30] });
  for (const sub of carRec.subRecords) {
    assert.ok(sub.slot >= 0);
    const o = sub.slot * INST;
    assert.ok(Math.abs(world.instances.f32[o + 3] - 10) < 1e-4, 'sub-record X moved atomically');
    assert.ok(Math.abs(world.instances.f32[o + 7] - 20) < 1e-4, 'sub-record Y moved atomically');
    assert.ok(Math.abs(world.instances.f32[o + 11] - 30) < 1e-4, 'sub-record Z moved atomically');
  }

  // Atomic movePosOnly() updates BOTH sub-records
  world.movePosOnly(carRec, -5, 4, 8);
  for (const sub of carRec.subRecords) {
    const o = sub.slot * INST;
    assert.ok(Math.abs(world.instances.f32[o + 3] - (-5)) < 1e-4);
    assert.ok(Math.abs(world.instances.f32[o + 7] - 4) < 1e-4);
    assert.ok(Math.abs(world.instances.f32[o + 11] - 8) < 1e-4);
  }

  // Atomic show(false/true) toggles visibility bits O(1) WITHOUT triggering listsDirty!
  world.listsDirty = false;
  world.show(carRec, false);
  assert.equal(world.listsDirty, false, 'hiding multi-material mesh uses O(1) GPU visibility bitflag path');
  for (const sub of carRec.subRecords) {
    assert.equal(world.instances.u32[sub.slot * INST + 14] & 1, 0, 'sub-record visibility bit cleared');
  }
  world.show(carRec, true);
  assert.equal(world.listsDirty, false);
  for (const sub of carRec.subRecords) {
    assert.equal(world.instances.u32[sub.slot * INST + 14] & 1, 1, 'sub-record visibility bit restored');
  }

  // Shared-slab vertex mutation: mutating parent mesh updates the ONE shared MeshEntry
  const patchedPos = new Float32Array(mesh.positions);
  patchedPos[0] = -2.5;
  await Promise.all(world.waits);
  assert.equal(world.updateVerticesInPlace('car', { pos: patchedPos }), true);
  assert.equal(world.meshes.size, 2, 'updateVerticesInPlace keeps shared slab intact');

  // Remove parent frees sub-materials and cleanly removes all sub-items on next sync
  world.remove(carRec);
  world.sync();
  assert.equal(world.lists.main.filter((it) => it.r.id === 'car').length, 0);
  world.dispose();
  assert.equal(memory(dev).buffers, 0, 'dispose frees all GPU buffers');
  assert.equal(log.errors.length, 0, `Fake-GPU errors: ${log.errors.join('; ')}`);
});

// ============================================================================
// 4. B2 — Scene-Wide renderOrder, 32-bit layerMask, pickLayerMasks & InstanceCuller
// ============================================================================
test('4. B2 renderOrder & 32-bit layerMask: zero-cost default, ascending sort across draw lists, pickLayerMasks table, InstanceCuller camLayerMask & renderOrder', () => {
  install();
  log.errors.length = 0;

  // 4a. Default unlayered scene has zero overhead (4 B pickLayerMasks)
  const { world: wDef } = makeFakeGpuScene({
    objects: [{ id: 'a', mesh: makeQuadMesh(), material: { color: [1, 1, 1] } }],
  });
  wDef.sync();
  assert.equal(wDef.hasRenderOrder, false);
  assert.equal(wDef.hasCustomLayers, false);
  const defMasks = wDef.getPickLayerMasks();
  assert.equal(defMasks.data.byteLength, 4, 'unlayered scene pickLayerMasks is 4 bytes ([1])');
  assert.equal(defMasks.data[0], 1);
  wDef.dispose();

  // 4b. Custom renderOrder & layerMask across opaque, blend, overlay, and pick lists
  const { dev, world } = makeFakeGpuScene({
    objects: [
      { id: 'late', mesh: makeQuadMesh(0), material: { color: [1, 0, 0] }, renderOrder: 10, layerMask: 1 },
      { id: 'early', mesh: makeQuadMesh(1), material: { color: [0, 1, 0] }, renderOrder: -5, layerMask: 2 },
      { id: 'mid', mesh: makeQuadMesh(2), material: { color: [0, 0, 1] }, renderOrder: 0, layerMask: 6 },
      { id: 'blendLate', mesh: makeQuadMesh(0), material: { color: [1, 1, 0], alphaMode: 'BLEND', opacity: 0.5 }, renderOrder: 4, layerMask: 2 },
      { id: 'blendEarly', mesh: makeQuadMesh(1), material: { color: [0, 1, 1], alphaMode: 'BLEND', opacity: 0.5 }, renderOrder: -2, layerMask: 1 },
      { id: 'ovLate', mesh: makeQuadMesh(0), material: { color: [1, 0, 1], depthTest: false }, renderOrder: 8, layerMask: 4 },
      { id: 'ovEarly', mesh: makeQuadMesh(1), material: { color: [1, 1, 1], depthTest: false }, renderOrder: 1, layerMask: 4 },
    ],
  });
  world.sync();

  assert.equal(world.hasRenderOrder, true);
  assert.equal(world.hasCustomLayers, true);
  assert.deepEqual(world.lists.main.map((i) => i.r.id), ['early', 'mid', 'late'], 'opaque main list sorts ascending by renderOrder');
  assert.deepEqual(world.lists.blend.map((i) => i.r.id), ['blendEarly', 'blendLate'], 'blend list sorts ascending by renderOrder');
  assert.deepEqual(world.lists.overlay.map((i) => i.r.id), ['ovEarly', 'ovLate'], 'overlay list sorts ascending by renderOrder');

  // Dynamic setRenderOrder flips sort order cleanly
  const lateRec = world.records.byId.get('late');
  world.setRenderOrder(lateRec, -20);
  world.sync();
  assert.deepEqual(world.lists.main.map((i) => i.r.id), ['late', 'early', 'mid'], 'setRenderOrder dynamically re-sorts draw list');

  // pickLayerMasks dense Uint32Array maps pickId -> layerMask & bumps version on setLayerMask
  const pm1 = world.getPickLayerMasks();
  const earlyRec = world.records.byId.get('early');
  const midRec = world.records.byId.get('mid');
  assert.equal(pm1.data[lateRec.pickId & 0xfffff], 1);
  assert.equal(pm1.data[earlyRec.pickId & 0xfffff], 2);
  assert.equal(pm1.data[midRec.pickId & 0xfffff], 6);

  world.setLayerMask(earlyRec, 0b1010);
  world.sync();
  const pm2 = world.getPickLayerMasks();
  assert.ok(pm2.version > pm1.version, 'setLayerMask bumps pickLayerMasks version');
  assert.equal(pm2.data[earlyRec.pickId & 0xfffff], 0b1010);

  // 4c. InstanceCuller packs bm.info.w = item.layerMask and u.params.w = camLayerMask
  const dummyBgl = dev.createBindGroupLayout({ entries: [] });
  const culler = new InstanceCuller(dev, dummyBgl, dummyBgl, 1, 'bgra8unorm', null, true);
  culler.syncBatches(world.lists.main, world.instances.buffer);
  assert.equal(culler.totalInstances, 3);
  const boundsU32 = new Uint32Array(culler.boundsBuf.mem.buffer);
  const expectedMasks = world.lists.main.map((it) => it.layerMask >>> 0);
  assert.deepEqual([boundsU32[7], boundsU32[15], boundsU32[23]], expectedMasks, 'InstanceCuller packs each instance layerMask into bm.info.w');

  const enc = dev.createCommandEncoder();
  const frustum = new Float32Array(24);
  const vp = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  culler.dispatch(enc, frustum, vp, null, false, 640, 360, Math.PI / 4, 0.1, null, 0b0010);
  dev.queue.submit([enc.finish()]);
  const uniU32 = new Uint32Array(culler.uniformBuf.mem.buffer);
  assert.equal(uniU32[43], 0b0010, 'InstanceCuller.dispatch writes camLayerMask into u.params.w');

  const enc2 = dev.createCommandEncoder();
  const fakeDepthTex = dev.createTexture({ size: [64, 64, 1], format: 'depth32float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT });
  culler.dispatchPass2(enc2, vp, fakeDepthTex.createView(), 64, 64, 0.1, 0b0100);
  dev.queue.submit([enc2.finish()]);
  const uniU32_2 = new Uint32Array(culler.uniformBufPass2.mem.buffer);
  assert.equal(uniU32_2[43], 0b0100, 'InstanceCuller.dispatchPass2 writes camLayerMask into u.params.w');

  fakeDepthTex.destroy();
  culler.destroy();
  world.dispose();
  assert.equal(log.errors.length, 0, `Fake-GPU errors: ${log.errors.join('; ')}`);
});

// ============================================================================
// 5. B2 — Sim Spatial World & BVH Casts 32-bit layerMask Filtering
// ============================================================================
test('5. B2 Sim BVH raycast / raycastBatch / sphereCast / overlap / castOne filter accurately by 32-bit layerMask', () => {
  const world = createSpatialWorld();
  // Foreground body at z = 2 on layer 2 (mask 2); background body at z = 6 on layer 1 (mask 1)
  world.addBody({ id: 'fg-layer2', type: 'static', shape: 'box', halfExtents: [1, 1, 1], pos: [0, 0, 2], layerMask: 2 });
  world.addBody({ id: 'bg-layer1', type: 'static', shape: 'box', halfExtents: [1, 1, 1], pos: [0, 0, 6], layerMask: 1 });
  world.addBody({ id: 'shared-12', type: 'static', shape: 'box', halfExtents: [1, 1, 1], pos: [5, 0, 2], layerMask: 3 });

  // Ray along +Z from origin: layerMask 1 MUST skip fg-layer2 and hit bg-layer1!
  const hit1 = world.raycast([0, 0, 0], [0, 0, 1], 100, { layerMask: 1 });
  assert.equal(hit1.hit, true);
  assert.equal(hit1.bodyId, 'bg-layer1', 'layerMask 1 skips layer-2 occluder and hits layer-1 body');

  // layerMask 2 hits foreground body
  const hit2 = world.raycast([0, 0, 0], [0, 0, 1], 100, { layerMask: 2 });
  assert.equal(hit2.hit, true);
  assert.equal(hit2.bodyId, 'fg-layer2');

  // layerMask 4 misses everything
  const hit4 = world.raycast([0, 0, 0], [0, 0, 1], 100, { layerMask: 4 });
  assert.equal(hit4.hit, false);

  // raycastBatch respects layerMask across multiple rays
  const origins = new Float32Array([0, 0, 0, 5, 0, 0]);
  const dirs = new Float32Array([0, 0, 1, 0, 0, 1]);
  const batch = world.raycastBatch(origins, dirs, 100, { layerMask: 1 });
  assert.equal(batch.count, 2);
  assert.equal(batch.hitCount, 2);
  assert.equal(batch.bodyIds[0], 'bg-layer1');
  assert.equal(batch.bodyIds[1], 'shared-12');

  // sphereCast & overlapSphere respect layerMask
  const sc = world.sphereCast([0, 0, 0], [0, 0, 1], 0.25, 100, { layerMask: 1 });
  assert.equal(sc.hit, true);
  assert.equal(sc.bodyId, 'bg-layer1');
  const ov = world.overlapSphere([0, 0, 2], 0.5, { layerMask: 1 });
  assert.equal(ov.length, 0, 'overlapSphere on layer 1 ignores layer-2 body at [0,0,2]');
  const ov2 = world.overlapSphere([0, 0, 2], 0.5, { layerMask: 2 });
  assert.deepEqual(ov2, ['fg-layer2']);

  // Low-level castOne respects layerMask vs bodyLayerMask
  const stubCast = (_tx, _ty, _tz, _axes, _aa, ox, oy, oz, dx, dy, dz, _hh, _r, maxT, onHit) => {
    const t = 2.0;
    if (t <= maxT) { HIT.set([t, ox + dx * t, oy + dy * t, oz + dz * t, 0, 0, -1]); onHit(); }
  };
  const skipOne = castOne(stubCast, [0, 0, -3], [0, 0, 1], 0, 10, { layerMask: 1, bodyLayerMask: 2 });
  assert.equal(skipOne.hit, false, 'castOne returns noHit when (layerMask & bodyLayerMask) === 0');
  const hitOne = castOne(stubCast, [0, 0, -3], [0, 0, 1], 0, 10, { layerMask: 2, bodyLayerMask: 2 });
  assert.equal(hitOne.hit, true);
  assert.equal(hitOne.distance, 2.0);
  world.dispose();
});

// ============================================================================
// 6. Live Rust Naga 31.0.1 WASM WGSL Validation (Zero-Grep Compiler Proof)
// ============================================================================
test('6. Live Rust Naga 31.0.1 WASM validates VIDEO_RESIZE_MIP_WGSL and updated InstanceCuller WGSL with 0 errors', (t) => {
  if (!validateWgslSync) {
    t.skip('gelatin-three-bridge Naga 31.0.1 WASM checkout not present alongside Gelatin');
    return;
  }

  // Validate video-textures.mjs compute shaders (cs_video_blit + cs_video_mip)
  const vRes = validateWgslSync(VIDEO_RESIZE_MIP_WGSL);
  assert.equal(vRes.ok, true, `VIDEO_RESIZE_MIP_WGSL failed Naga 31.0.1: ${vRes.error}`);

  // Capture InstanceCuller standard compute WGSL modules via Fake-GPU shader logger and validate EVERY ONE in Naga 31.0.1!
  install();
  log.shaderLayers.length = 0;
  const dev = makeDevice();
  const dummyBgl = dev.createBindGroupLayout({ entries: [] });
  const culler = new InstanceCuller(dev, dummyBgl, dummyBgl, 1, 'bgra8unorm', null, true);
  assert.ok(log.shaderLayers.length >= 1, 'InstanceCuller compiled its WGSL compute modules');
  for (let i = 0; i < log.shaderLayers.length; i++) {
    const res = validateWgslSync(log.shaderLayers[i]);
    assert.equal(res.ok, true, `InstanceCuller shader #${i} failed Naga 31.0.1: ${res.error}`);
  }
  culler.destroy();
});

// ============================================================================
// 7. Regression (#693 Bug #8): Lazy restSkin -> dynamicSkin Promotion Invalidates
//    GPURenderBundles on scene-joints Realloc & Updates Crowd Instance Joint Offset
// ============================================================================
test('7. Regression (#693 Bug #8): lazy restSkin promotion invalidates bundlesDirty on scene-joints realloc and updates crowd joint offset', () => {
  install();
  log.errors.length = 0;

  const mesh = makeQuadMesh();
  const vc = mesh.positions.length / 3;
  mesh.joints = new Uint16Array(vc * 4);
  mesh.weights = new Float32Array(vc * 4);
  for (let i = 0; i < vc; i++) mesh.weights[i * 4] = 1;

  // No scene.skins provided -> starts on restSkin (small joints buffer)
  const { world } = makeFakeGpuScene({
    objects: [{ id: 'rigged', mesh, material: { color: [0.8, 0.4, 0.2] } }],
  });
  world.sync();
  world.bundlesDirty = false;
  world.cullDirty = false;

  const rec = world.records.byId.get('rigged');
  const oldJointsBuf = world.joints.buffer;
  const oldCrowdGroup = world.crowdSkinGroup;
  assert.ok(oldJointsBuf && !oldJointsBuf.destroyed);

  // Promote restSkin -> 64-joint dynamic skin via updateSkin (triggers scene-joints resize & old buffer destroy!)
  const pose64 = new Float32Array(64 * 16);
  for (let j = 0; j < 64; j++) { pose64[j * 16] = pose64[j * 16 + 5] = pose64[j * 16 + 10] = pose64[j * 16 + 15] = 1; }
  assert.equal(world.updateSkin('rigged', pose64), true);

  const reallocated = world.sync();
  assert.equal(oldJointsBuf.destroyed, true, 'scene-joints buffer grew and destroyed the old buffer');
  assert.equal(reallocated, true, 'sync() MUST return true when scene-joints reallocates');
  assert.equal(world.bundlesDirty, true, 'bundlesDirty MUST be invalidated so GPURenderBundle does not execute destroyed scene-joints');
  assert.equal(world.cullDirty, true);
  assert.notEqual(world.crowdSkinGroup, oldCrowdGroup, 'crowdSkinGroup recreated against new live joints buffer');
  assert.equal(world.joints.buffer.destroyed, false);
  const crowdJointsBinding = world.crowdSkinGroup.entries.find((e) => e.binding === 1);
  assert.equal(crowdJointsBinding.resource.buffer, world.joints.buffer, 'crowdSkinGroup binding 1 points at live joints buffer');

  // Verify crowd-skinned instance word ids.x (u[slot*16 + 12]) updated with new joint offset & jointCount=64
  const INST = RENDER_INSTANCE_BYTES / 4;
  const idsX = world.instances.u32[rec.slot * INST + 12];
  assert.equal(idsX & 0xfffff, (rec.skin.at * 4) & 0xfffff, 'crowd joint offset updated in instance buffer');
  assert.equal((idsX >>> 20) & 0xfff, 64, 'crowd joint count updated to 64 in instance buffer');

  // Steady-state animation frame MUST NOT invalidate GPURenderBundles!
  world.bundlesDirty = false;
  world.cullDirty = false;
  pose64[12] = 0.5;
  assert.equal(world.updateSkin('rigged', pose64), true);
  assert.equal(world.sync(), false, 'in-place steady-state skinning update does not reallocate or force bundle rebuild');
  assert.equal(world.bundlesDirty, false);

  world.dispose();
  assert.equal(log.errors.length, 0, `Fake-GPU errors: ${log.errors.join('; ')}`);
});
