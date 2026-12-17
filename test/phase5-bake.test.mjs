// Phase 5 `.g4pack` Cold-Boot Compiled Scene Snapshot Pipeline & CLI Tests.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

import {
  bakeSceneSnapshot,
  crc32Bytes,
  G4PACK_FLAGS,
  G4PACK_HEADER_BYTES,
  G4PACK_MAGIC,
  G4PACK_SECTION,
  G4PACK_TOC_ENTRY_BYTES,
  G4PACK_VERSION,
  inspectSceneSnapshot,
  loadSceneSnapshot,
} from '../src/bake/index.mjs';
import { createScene, entryTransform, findObject, packCompactScatter } from '../src/core/index.mjs';
import { createIR, materializeIRToScene } from '../src/ir/index.mjs';
import { bevelBox, sphere, torus } from '../src/geom/index.mjs';
import { exportGLB } from '../src/gltf/index.mjs';
import { lintScene } from '../src/agent/index.mjs';
import { renderSoftware } from '../src/viewer/software.mjs';
import { buildCwbvhWasm, buildMeshletDagWasm, traceRayCwbvhWasm } from '../src/wasm/index.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

function makeRgbaTexture(w, h, name = 'albedo') {
  const rgba = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const o = (y * w + x) * 4;
      rgba[o] = (x * 7) & 0xff;
      rgba[o + 1] = (y * 11) & 0xff;
      rgba[o + 2] = ((x ^ y) * 5) & 0xff;
      rgba[o + 3] = 255;
    }
  }
  return { name, width: w, height: h, rgba, srgb: true, wrapS: 'repeat', wrapT: 'repeat' };
}

function makeRichScene() {
  const scene = createScene({
    preset: 'studio',
    exposure: 1.15,
    hdri: { width: 8, height: 4, data: Float32Array.from({ length: 8 * 4 * 4 }, (_, i) => (i % 4 === 3 ? 1 : 0.25 + (i % 7) * 0.1)) },
  });
  scene.style = { mode: 'toon', bands: 3, outlineWidth: 2 };
  scene.camera = { eye: [3, 2.2, 5], target: [0, 0.8, 0], fovDeg: 45, near: 0.1, far: 200 };
  scene.addGiVolume({ id: 'room_main', min: [-6, 0, -6], max: [6, 3.5, 6], probeCounts: [6, 4, 6], priority: 1 });
  scene.addLight({ id: 'key', type: 'point', pos: [2, 3, 2], color: '#fff3e0', intensity: 12, range: 14 });
  scene.addLight({ id: 'fill', type: 'spot', pos: [-3, 2.5, 1], dir: [0.6, -0.5, -0.2], color: '#cce4ff', intensity: 6, outerCone: 0.6 });

  const texAlbedo = makeRgbaTexture(16, 16, 'wall_albedo');
  const fakeKtx2Bytes = Uint8Array.from([0xab, 0x4b, 0x54, 0x58, 0x20, 0x32, 0x30, 0xbb, 1, 2, 3, 4, 5, 6, 7, 8]);
  const texKtx = {
    name: 'norm_ktx2',
    width: 16,
    height: 16,
    srgb: false,
    compressed: true,
    gpuFormat: 'bc7-rgba-unorm',
    ktx2: { width: 16, height: 16, srgb: false, gpuFormat: 'bc7-rgba-unorm', compressed: true, bytes: fakeKtx2Bytes },
  };

  const floorMesh = bevelBox(8, 0.2, 8, 0.02);
  // Add per-vertex baked light + uvs1 lightmap coords
  floorMesh.uvs1 = new Float32Array((floorMesh.positions.length / 3) * 2).fill(0.5);
  floorMesh.bakedLight = new Float32Array(floorMesh.positions.length).fill(0.42);

  const ballMesh = sphere(0.55, 24, 16);
  ballMesh.morphTargets = [{ name: 'squash', positions: new Float32Array(ballMesh.positions.length).fill(0.01) }];

  const ringMesh = torus(0.45, 0.12, 20, 12);

  scene.add('floor', floorMesh, { id: 'stone', color: '#8a857e', roughness: 0.78, baseColorTexture: texAlbedo, normalTexture: texKtx }, { pos: [0, -0.1, 0], isGround: true });
  scene.add('hero_ball', ballMesh, { id: 'paint', color: '#c84b31', roughness: 0.35, metallic: 0.1 }, { pos: [0, 0.55, 0], rot: [0.1, 0.6, 0], morphWeights: [0.25] });
  // Instanced duplicate sharing ballMesh & paint material
  scene.add('side_ball', ballMesh, 'paint', { pos: [1.8, 0.55, -0.8], scale: 0.75 });
  scene.add('ring', ringMesh, { id: 'brass', color: '#d4a94e', roughness: 0.28, metallic: 0.92 }, { pos: [-1.4, 0.6, 0.5], rot: [0.4, 0.2, 0.1], floatingAllowed: true });

  // Compact scatter layer
  const scatterRecords = packCompactScatter([
    { pos: [-2.5, 0.25, -2.0], scale: 0.45 },
    { pos: [2.4, 0.25, -2.2], scale: 0.45 },
    { pos: [2.2, 0.25, 2.1], scale: 0.45 },
  ]);
  scene.addScatter('pebbles', ballMesh, 'stone', scatterRecords, 3, { maxDistance: 40 });

  // Skins & animation clip
  scene.skins = [{
    name: 'simple_rig',
    jointCount: 2,
    names: ['root', 'tip'],
    parents: new Int32Array([-1, 0]),
    inverseBindMatrices: Float32Array.from([
      1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
      1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, -1, 0, 1,
    ]),
  }];
  scene.animations = [{
    name: 'bob',
    duration: 1.0,
    tracks: [{
      target: 'hero_ball',
      path: 'translation',
      interpolation: 'LINEAR',
      times: new Float32Array([0, 0.5, 1.0]),
      values: new Float32Array([0, 0.55, 0, 0, 0.95, 0, 0, 0.55, 0]),
    }],
  }];

  // Baked DDGI probes
  scene.bakedProbes = [{
    id: 'room_main',
    min: [-6, 0, -6],
    max: [6, 3.5, 6],
    probeCounts: [4, 2, 4],
    irradianceSize: 6,
    distanceSize: 14,
    shOrder: 2,
    irradiance: Float32Array.from({ length: 32 * 9 * 3 }, (_, i) => (i % 27) * 0.03),
    distance: Float32Array.from({ length: 32 * 4 }, (_, i) => 1.5 + (i % 5) * 0.2),
    states: new Uint8Array(32).fill(1),
  }];

  return scene;
}

test('bake/format: 16-byte alignment, deterministic contentHash, zero-copy views & sync inspectSceneSnapshot', async () => {
  const scene = makeRichScene();
  const baked1 = await bakeSceneSnapshot(scene, { meshlets: true, cwbvh: true, compress: 'none' });
  const baked2 = await bakeSceneSnapshot(scene, { meshlets: true, cwbvh: true, compress: 'none' });

  // Magic, version, flags & deterministic hash
  assert.equal(String.fromCharCode(...baked1.bytes.subarray(0, 4)), G4PACK_MAGIC);
  const dv = new DataView(baked1.bytes.buffer, baked1.bytes.byteOffset, baked1.bytes.byteLength);
  assert.equal(dv.getUint32(4, true), G4PACK_VERSION);
  assert.equal(baked1.manifest.contentHash, baked2.manifest.contentHash);
  assert.deepEqual(baked1.bytes, baked2.bytes);

  const info = inspectSceneSnapshot(baked1.bytes);
  assert.equal(info.version, 1);
  assert.equal(info.contentHash, baked1.manifest.contentHash);
  assert.ok((info.flags & G4PACK_FLAGS.MESHLETS) !== 0);
  assert.ok((info.flags & G4PACK_FLAGS.CWBVH) !== 0);
  assert.ok((info.flags & G4PACK_FLAGS.PROBES) !== 0);
  assert.equal(info.flags & G4PACK_FLAGS.COMPRESSED, 0);
  for (const sec of info.sections) {
    assert.equal(sec.offset % 16, 0, `section ${sec.name} offset ${sec.offset} not 16-byte aligned`);
  }

  // Zero-copy hydration check on uncompressed snapshot
  const loaded = await loadSceneSnapshot(baked1.bytes);
  assert.equal(loaded.scene.objects[0].mesh.positions.buffer, baked1.bytes.buffer);
  assert.equal(loaded.scene.objects[0].solvedMatrix.buffer, baked1.bytes.buffer);
  assert.equal(loaded.clodAssets[0].quantVerts.buffer, baked1.bytes.buffer);
  assert.equal(loaded.cwbvhBlas[0].nodes.buffer, baked1.bytes.buffer);
  assert.equal(loaded.bakedProbes[0].irradiance.buffer, baked1.bytes.buffer);
  assert.equal(loaded.scene.scatterLayers[0].records.buffer, baked1.bytes.buffer);

  // Deduplication: hero_ball and side_ball share the exact same hydrated mesh & material objects
  const hero = findObject(loaded.scene, 'hero_ball');
  const side = findObject(loaded.scene, 'side_ball');
  assert.equal(hero.mesh, side.mesh);
  assert.equal(hero.material, side.material);
  assert.equal(loaded.manifest.meshes.length, 3);
});

test('bake/roundtrip: full scene fidelity (textures, KTX2, bakedLight, probes, scatter, anim, lint & software render parity)', async () => {
  const orig = makeRichScene();
  const baked = await bakeSceneSnapshot(orig, { meshlets: true, cwbvh: true, compress: 'deflate-raw' });
  const loaded = await loadSceneSnapshot(baked.bytes);
  const sc = loaded.scene;

  // Metadata, style, camera, environment + inline HDRI, GI volumes, lights
  assert.deepEqual(sc.style, orig.style);
  assert.deepEqual(sc.camera, orig.camera);
  assert.equal(sc.giVolumes.length, 1);
  assert.equal(sc.giVolumes[0].id, 'room_main');
  assert.equal(sc.lights.length, 2);
  assert.equal(sc.environment.hdri.width, 8);
  assert.deepEqual(sc.environment.hdri.data, orig.environment.hdri.data);

  // Meshes: bakedLight, uvs1, morphTargets, morphWeights
  const floorObj = findObject(sc, 'floor');
  assert.deepEqual(floorObj.mesh.uvs1, orig.objects[0].mesh.uvs1);
  assert.deepEqual(floorObj.mesh.bakedLight, orig.objects[0].mesh.bakedLight);
  assert.deepEqual(floorObj.material.baseColorTexture.rgba, orig.objects[0].material.baseColorTexture.rgba);
  assert.deepEqual(floorObj.material.normalTexture.ktx2.bytes, orig.objects[0].material.normalTexture.ktx2.bytes);

  const heroObj = findObject(sc, 'hero_ball');
  assert.equal(heroObj.mesh.morphTargets.length, 1);
  assert.equal(heroObj.mesh.morphTargets[0].name, 'squash');
  assert.deepEqual(Array.from(heroObj.morphWeights), [0.25]);

  // Solved world matrix matches entryTransform exactly
  const origTf = entryTransform(orig.objects[1]);
  const loadedTf = entryTransform(heroObj);
  for (let i = 0; i < 16; i++) {
    assert.ok(Math.abs(heroObj.solvedMatrix[i] - origTf.matrix[i]) < 1e-6);
    assert.ok(Math.abs(loadedTf.matrix[i] - origTf.matrix[i]) < 1e-6);
  }

  // Scatter, skins, animations, baked DDGI probes
  assert.equal(sc.scatterLayers.length, 1);
  assert.equal(sc.scatterLayers[0].count, 3);
  assert.deepEqual(sc.scatterLayers[0].records, new Uint8Array(orig.scatterLayers[0].records));
  assert.equal(sc.skins.length, 1);
  assert.deepEqual(sc.skins[0].parents, orig.skins[0].parents);
  assert.equal(sc.animations.length, 1);
  assert.deepEqual(sc.animations[0].tracks[0].values, orig.animations[0].tracks[0].values);
  assert.equal(loaded.bakedProbes.length, 1);
  assert.deepEqual(loaded.bakedProbes[0].irradiance, orig.bakedProbes[0].irradiance);
  assert.deepEqual(loaded.bakedProbes[0].states, orig.bakedProbes[0].states);

  // Lint cleanliness + pixel-exact software render parity
  const lintRes = lintScene(sc, { checkFraming: false });
  assert.equal(lintRes.diagnostics.filter((d) => d.severity === 'error').length, 0, JSON.stringify(lintRes.diagnostics));

  const imgOrig = renderSoftware(orig, orig.camera, { width: 64, height: 48 });
  const imgHydrated = renderSoftware(sc, sc.camera, { width: 64, height: 48 });
  assert.deepEqual(imgHydrated.rgba, imgOrig.rgba);
});

test('bake/ir: compiles gelatin.ir.v1 with solved constraints, giVolumes & optional embedded IR', async () => {
  const ir = createIR({
    base: {
      floor: { generator: 'bevelBox', params: { width: 6, height: 0.2, length: 6, bevel: 0 }, material: { color: '#707070', roughness: 0.8 }, isGround: true },
      table: { generator: 'bevelBox', params: { width: 1.4, height: 0.8, length: 0.9, bevel: 0.02 }, material: { color: '#8a6240', roughness: 0.65 } },
      lamp: { generator: 'sphere', params: { radius: 0.2, widthSegs: 16, heightSegs: 12 }, material: { color: '#e6c278', roughness: 0.3 } },
    },
    layout: {
      constraints: [
        { kind: 'ground', subject: 'floor' },
        { kind: 'atop', subject: 'table', target: 'floor' },
        { kind: 'atop', subject: 'lamp', target: 'table' },
      ],
    },
    giVolumes: [{ id: 'study', min: [-3, 0, -3], max: [3, 3, 3], probeCounts: [6, 4, 6] }],
  });

  const refScene = materializeIRToScene(ir);
  const baked = await bakeSceneSnapshot(ir, { meshlets: true, cwbvh: true, includeIr: true, compress: 'deflate-raw' });
  const loaded = await loadSceneSnapshot(baked.bytes);

  assert.ok(loaded.ir && loaded.ir.schema === 'gelatin.ir.v1');
  assert.equal(loaded.scene.objects.length, refScene.objects.length);
  assert.equal(loaded.scene.giVolumes.length, 1);

  for (const refObj of refScene.objects) {
    const gotObj = findObject(loaded.scene, refObj.id);
    assert.ok(gotObj, `missing ${refObj.id}`);
    const mRef = entryTransform(refObj).matrix;
    const mGot = gotObj.solvedMatrix;
    for (let i = 0; i < 16; i++) assert.ok(Math.abs(mGot[i] - mRef[i]) < 1e-5);
  }
});

test('bake/accel: hydrated CLOD meshlet DAGs & 8-wide CWBVH BLAS trace rays accurately', async () => {
  const scene = createScene('studio');
  const sph = sphere(1.0, 32, 24);
  const tor = torus(0.8, 0.25, 28, 16);
  scene.add('unit_sphere', sph, { id: 'm1', color: '#8899aa' });
  scene.add('unit_torus', tor, { id: 'm2', color: '#aa8877' }, { pos: [3, 0, 0] });

  const baked = await bakeSceneSnapshot(scene, { meshlets: true, cwbvh: true, compress: 'deflate-raw' });
  assert.ok(baked.stats.meshletCount > 4);
  assert.ok(baked.stats.cwbvhNodes >= 2);

  const loaded = await loadSceneSnapshot(baked.bytes);
  assert.equal(loaded.clodAssets.length, 2);
  assert.equal(loaded.cwbvhBlas.length, 2);

  const sphereDag = loaded.clodAssets[0];
  const refDag = buildMeshletDagWasm(sph);
  assert.deepEqual(sphereDag.header, refDag.header);
  assert.deepEqual(sphereDag.quantVerts, refDag.quantVerts);
  assert.deepEqual(sphereDag.meshletVerts, refDag.meshletVerts);
  assert.deepEqual(sphereDag.meshletTris, refDag.meshletTris);
  assert.deepEqual(sphereDag.descriptors, refDag.descriptors);
  assert.deepEqual(sphereDag.bvhNodes, refDag.bvhNodes);
  assert.ok(sphereDag.clusterCount > 2);
  assert.ok(sphereDag.lodLevels >= 1);
  assert.ok(sphereDag.coneCullRatio > 0.2, `expected coneCullRatio > 0.2, got ${sphereDag.coneCullRatio}`);
  assert.equal(sphereDag.descriptorsF32.byteLength, sphereDag.descriptors.byteLength);

  // Verify bit-identical CWBVH BLAS and trace rays directly against hydrated buffer
  const sphereBlas = loaded.cwbvhBlas[0];
  const refBlas = buildCwbvhWasm(sph);
  assert.deepEqual(sphereBlas.header, refBlas.header);
  assert.deepEqual(sphereBlas.nodes, refBlas.nodes);
  assert.deepEqual(sphereBlas.triIndices, refBlas.triIndices);
  const hit = traceRayCwbvhWasm(sphereBlas, loaded.scene.objects[0].mesh, [0.13, 0.17, 5], [0, 0, -1], 20);
  const expectedT = 5 - Math.sqrt(1 - (0.13 * 0.13 + 0.17 * 0.17));
  assert.equal(hit.hit, true);
  assert.ok(Math.abs(hit.t - expectedT) < 0.02, `expected t ~= ${expectedT.toFixed(4)} on unit sphere, got ${hit.t}`);
  assert.ok(hit.triTests <= 16, `expected efficient CWBVH traversal, got ${hit.triTests} triTests`);

  // Miss ray outside unit sphere
  const miss = traceRayCwbvhWasm(sphereBlas, loaded.scene.objects[0].mesh, [2.5, 0, 5], [0, 0, -1], 20);
  assert.equal(miss.hit, false);
});

test('bake/compression: deflate-raw, gzip & Web Streams CompressionStream/DecompressionStream cross-interop', async (t) => {
  const scene = makeRichScene();
  const none = await bakeSceneSnapshot(scene, { meshlets: true, cwbvh: true, compress: 'none' });
  const rawZlib = await bakeSceneSnapshot(scene, { meshlets: true, cwbvh: true, compress: 'deflate-raw', preferWebStreams: false });
  const rawWeb = await bakeSceneSnapshot(scene, { meshlets: true, cwbvh: true, compress: 'deflate-raw', preferWebStreams: true });
  const gzWeb = await bakeSceneSnapshot(scene, { meshlets: true, cwbvh: true, compress: 'gzip', preferWebStreams: true });

  t.diagnostic(
    `Compression sizes: none=${none.bytes.byteLength} B | deflate-raw(zlib)=${rawZlib.bytes.byteLength} B (${rawZlib.stats.compressionRatio}x) | deflate-raw(web)=${rawWeb.bytes.byteLength} B (${rawWeb.stats.compressionRatio}x) | gzip(web)=${gzWeb.bytes.byteLength} B (${gzWeb.stats.compressionRatio}x)`,
  );

  assert.ok(rawZlib.bytes.byteLength < none.bytes.byteLength * 0.75);
  assert.ok(rawWeb.bytes.byteLength < none.bytes.byteLength * 0.75);
  assert.ok(gzWeb.bytes.byteLength < none.bytes.byteLength * 0.75);
  assert.equal(rawZlib.manifest.contentHash, none.manifest.contentHash);
  assert.equal(rawWeb.manifest.contentHash, none.manifest.contentHash);
  assert.equal(gzWeb.manifest.contentHash, none.manifest.contentHash);

  // Cross-decode: Web Streams encoded -> Node zlib decoded, and Node zlib encoded -> Web Streams decoded
  const dec1 = await loadSceneSnapshot(rawWeb.bytes, { preferWebStreams: false });
  const dec2 = await loadSceneSnapshot(rawZlib.bytes, { preferWebStreams: true });
  const dec3 = await loadSceneSnapshot(gzWeb.bytes, { preferWebStreams: true });
  assert.equal(dec1.manifest.contentHash, none.manifest.contentHash);
  assert.equal(dec2.manifest.contentHash, none.manifest.contentHash);
  assert.equal(dec3.manifest.contentHash, none.manifest.contentHash);
  assert.deepEqual(dec1.scene.objects[1].mesh.positions, dec2.scene.objects[1].mesh.positions);
  assert.deepEqual(dec1.scene.objects[1].mesh.positions, dec3.scene.objects[1].mesh.positions);
});

test('bake/perf: multi-mesh scene cold hydrate < 25 ms target', async (t) => {
  const scene = createScene('studio');
  const tex = makeRgbaTexture(128, 128, 'atlas');
  scene.addMaterial({ id: 'shared', color: '#889099', roughness: 0.55, baseColorTexture: tex });
  scene.addGiVolume({ id: 'hall', min: [-20, 0, -20], max: [20, 6, 20], probeCounts: [8, 4, 8] });

  const meshes = [
    sphere(0.6, 24, 16),
    torus(0.7, 0.2, 24, 12),
    bevelBox(1.2, 0.8, 0.9, 0.04),
    bevelBox(2.4, 0.2, 2.4, 0.02),
    sphere(0.4, 18, 12),
    torus(0.5, 0.15, 20, 10),
  ];
  for (let i = 0; i < 180; i++) {
    const m = meshes[i % meshes.length];
    scene.add(`inst_${i}`, m, 'shared', { pos: [(i % 15) * 2 - 14, 0.5, Math.floor(i / 15) * 2 - 12], rot: [0, i * 0.17, 0] });
  }
  const scatterRecs = packCompactScatter(Array.from({ length: 1000 }, (_, i) => ({ pos: [(i % 40) - 20, 0, Math.floor(i / 40) - 12], scale: 0.3 })));
  scene.addScatter('grass', meshes[0], 'shared', scatterRecs, 1000);
  scene.bakedProbes = [{
    id: 'hall',
    min: [-20, 0, -20],
    max: [20, 6, 20],
    probeCounts: [8, 4, 8],
    irradiance: new Float32Array(256 * 27),
    distance: new Float32Array(256 * 16),
    states: new Uint8Array(256).fill(1),
  }];

  const rawPack = await bakeSceneSnapshot(scene, { meshlets: true, cwbvh: true, compress: 'none' });
  const compPack = await bakeSceneSnapshot(scene, { meshlets: true, cwbvh: true, compress: 'deflate-raw' });

  // Warmup + measure hydrate times
  await loadSceneSnapshot(rawPack.bytes);
  const rawLoaded = await loadSceneSnapshot(rawPack.bytes);
  const compLoaded = await loadSceneSnapshot(compPack.bytes);

  t.diagnostic(
    `Multi-mesh (180 objs + 1000 scatter + 6 CLOD + 6 CWBVH + 256 probes + 128x128 tex): ` +
    `raw=${(rawPack.bytes.byteLength / 1024).toFixed(1)} KB hydrate=${rawLoaded.loadMs} ms | ` +
    `deflate-raw=${(compPack.bytes.byteLength / 1024).toFixed(1)} KB (${compPack.stats.compressionRatio}x) hydrate=${compLoaded.loadMs} ms`,
  );

  assert.equal(rawLoaded.scene.objects.length, 180);
  assert.equal(compLoaded.scene.objects.length, 180);
  assert.equal(compLoaded.clodAssets.length, 6);
  assert.equal(compLoaded.cwbvhBlas.length, 6);
  const hydrateLimitMs = process.env.CI ? 100 : 25;
  assert.ok(rawLoaded.loadMs < hydrateLimitMs, `Expected uncompressed hydrate < ${hydrateLimitMs} ms, got ${rawLoaded.loadMs} ms`);
  assert.ok(compLoaded.loadMs < hydrateLimitMs, `Expected compressed hydrate < ${hydrateLimitMs} ms, got ${compLoaded.loadMs} ms`);
});

test('bake/security: untrusted input bounds validation & misaligned buffer handling (zero OOB crashes)', async () => {
  const scene = createScene('studio');
  scene.add('box', bevelBox(1, 1, 1, 0), { id: 'm', color: '#888888' });
  const valid = await bakeSceneSnapshot(scene, { compress: 'none' });

  // 1. Misaligned caller Uint8Array view (byteOffset = 3) must hydrate cleanly without RangeError
  const padded = new Uint8Array(valid.bytes.byteLength + 7);
  padded.set(valid.bytes, 3);
  const misalignedView = padded.subarray(3, 3 + valid.bytes.byteLength);
  const okMisaligned = await loadSceneSnapshot(misalignedView);
  assert.equal(okMisaligned.scene.objects.length, 1);

  // 2. Truncated buffer
  await assert.rejects(() => loadSceneSnapshot(valid.bytes.subarray(0, 20)), /too small/i);

  // 3. Invalid magic
  const badMagic = valid.bytes.slice();
  badMagic[0] = 0x00;
  await assert.rejects(() => loadSceneSnapshot(badMagic), /magic/i);

  // 4. Unsupported version
  const badVer = valid.bytes.slice();
  new DataView(badVer.buffer).setUint32(4, 99, true);
  await assert.rejects(() => loadSceneSnapshot(badVer), /version/i);

  // 5. Corrupt header CRC
  const badHdrCrc = valid.bytes.slice();
  badHdrCrc[40] ^= 0xff;
  await assert.rejects(() => loadSceneSnapshot(badHdrCrc), /CRC/i);

  // 6. Corrupt payload byte caught by section CRC
  const badPayload = valid.bytes.slice();
  badPayload[badPayload.byteLength - 1] ^= 0x55;
  await assert.rejects(() => loadSceneSnapshot(badPayload), /CRC/i);

  // 7. Declared section rawBytes exceeding maxSectionBytes limit
  await assert.rejects(() => loadSceneSnapshot(valid.bytes, { maxSectionBytes: 32 }), /maxSectionBytes|exceeds/i);

  // 8. Craft a valid-CRC header with out-of-bounds section offset
  const oobBuf = valid.bytes.slice();
  const dv = new DataView(oobBuf.buffer);
  dv.setUint32(G4PACK_HEADER_BYTES + 8, oobBuf.byteLength + 64, true); // section[0].offset OOB
  dv.setUint32(40, 0, true);
  const tocEnd = G4PACK_HEADER_BYTES + dv.getUint32(12, true) * G4PACK_TOC_ENTRY_BYTES;
  dv.setUint32(40, crc32Bytes(oobBuf, 0, tocEnd), true);
  await assert.rejects(() => loadSceneSnapshot(oobBuf), /out of bounds/i);

  // 9. Craft a valid-CRC pack whose MANIFEST contains prototype-pollution key "__proto__"
  const poisonJson = new TextEncoder().encode('{"format":"gelatin.g4pack.v1","__proto__":{"polluted":true}}');
  const secOff = 96; // aligned >= 48 + 32
  const totalLen = secOff + ((poisonJson.byteLength + 15) & ~15);
  const poisonPack = new Uint8Array(totalLen);
  const pdv = new DataView(poisonPack.buffer);
  poisonPack.set([0x47, 0x34, 0x50, 0x4b], 0);
  pdv.setUint32(4, 1, true);
  pdv.setUint32(8, 0, true);
  pdv.setUint32(12, 1, true);
  pdv.setUint32(16, 48, true);
  pdv.setUint32(20, totalLen, true);
  pdv.setUint32(48 + 0, G4PACK_SECTION.MANIFEST, true);
  pdv.setUint32(48 + 4, 0, true);
  pdv.setUint32(48 + 8, secOff, true);
  pdv.setUint32(48 + 12, poisonJson.byteLength, true);
  pdv.setUint32(48 + 16, poisonJson.byteLength, true);
  pdv.setUint32(48 + 20, crc32Bytes(poisonJson), true);
  poisonPack.set(poisonJson, secOff);
  pdv.setUint32(40, crc32Bytes(poisonPack, 0, 80), true);
  await assert.rejects(() => loadSceneSnapshot(poisonPack, { verifyHash: false }), /forbidden key|__proto__/i);
  assert.equal(({}).polluted, undefined);
});

test('bake/cli: gelatin.mjs bake & build-meshlets work on .json IR and .glb inputs', async () => {
  const helpOut = execFileSync(process.execPath, ['gelatin.mjs', 'help'], { cwd: ROOT, encoding: 'utf8' });
  assert.match(helpOut, /(?:npx gelatin|gelatin\.mjs) bake\b/);
  assert.match(helpOut, /(?:npx gelatin|gelatin\.mjs) build-meshlets\b/);

  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'gelatin-bake-cli-'));
  try {
    // 1. IR JSON -> bake --meshlets --cwbvh --compress -> loadSceneSnapshot
    const irPath = path.join(tmpDir, 'scene.ir.json');
    const irPackPath = path.join(tmpDir, 'out', 'scene.g4pack');
    const irDoc = createIR({
      base: {
        floor: { generator: 'bevelBox', params: { width: 4, height: 0.2, length: 4, bevel: 0 }, material: { color: '#777777' }, isGround: true },
        orb: { generator: 'sphere', params: { radius: 0.4, widthSegs: 16, heightSegs: 12 }, material: { color: '#cc5533' } },
      },
      layout: { constraints: [{ kind: 'ground', subject: 'floor' }, { kind: 'atop', subject: 'orb', target: 'floor' }] },
    });
    await fs.writeFile(irPath, JSON.stringify(irDoc), 'utf8');

    const bakeOut = JSON.parse(execFileSync(
      process.execPath,
      ['gelatin.mjs', 'bake', irPath, '--out', irPackPath, '--meshlets', '--cwbvh', '--compress'],
      { cwd: ROOT, encoding: 'utf8' },
    ));
    assert.equal(bakeOut.status, 'ok');
    assert.equal(bakeOut.command, 'bake');
    assert.equal(bakeOut.inputKind, 'json');
    assert.ok(bakeOut.stats.meshletCount > 0);
    assert.ok(bakeOut.stats.cwbvhNodes > 0);

    const irLoaded = await loadSceneSnapshot(await fs.readFile(irPackPath));
    assert.equal(irLoaded.scene.objects.length, 2);
    assert.equal(irLoaded.clodAssets.length, 2);
    assert.equal(irLoaded.cwbvhBlas.length, 2);

    // 2. GLB -> bake & build-meshlets -> loadSceneSnapshot
    const glbScene = createScene('studio');
    glbScene.add('torus_prop', torus(0.6, 0.2, 24, 12), { id: 'metal', color: '#b0b8c0', metallic: 0.9, roughness: 0.25 });
    const glbPath = path.join(tmpDir, 'prop.glb');
    await fs.writeFile(glbPath, exportGLB(glbScene));

    const glbPackPath = path.join(tmpDir, 'prop.g4pack');
    const glbBake = JSON.parse(execFileSync(
      process.execPath,
      ['gelatin.mjs', 'bake', glbPath, '--out', glbPackPath, '--meshlets', '--cwbvh', '--compress'],
      { cwd: ROOT, encoding: 'utf8' },
    ));
    assert.equal(glbBake.status, 'ok');
    assert.equal(glbBake.inputKind, 'glb');
    const glbLoaded = await loadSceneSnapshot(await fs.readFile(glbPackPath));
    assert.equal(glbLoaded.scene.objects.length, 1);
    assert.equal(glbLoaded.clodAssets.length, 1);
    assert.equal(glbLoaded.cwbvhBlas.length, 1);

    const meshletsPackPath = path.join(tmpDir, 'prop.meshlets.g4pack');
    const meshletsOut = JSON.parse(execFileSync(
      process.execPath,
      ['gelatin.mjs', 'build-meshlets', glbPath, '--out', meshletsPackPath, '--compress'],
      { cwd: ROOT, encoding: 'utf8' },
    ));
    assert.equal(meshletsOut.status, 'ok');
    assert.equal(meshletsOut.command, 'build-meshlets');
    const meshletsLoaded = await loadSceneSnapshot(await fs.readFile(meshletsPackPath));
    assert.equal(meshletsLoaded.manifest.includeGeometry, false);
    assert.equal(meshletsLoaded.clodAssets.length, 1);
    assert.ok(meshletsLoaded.clodAssets[0].clusterCount >= 1);
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true });
  }
});
