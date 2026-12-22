import test from 'node:test';
import assert from 'node:assert/strict';
import {
  createScene,
  defineMaterial,
  geom,
  packCompactScatter,
  unpackCompactScatter,
  renderSoftware,
} from '../src/index.mjs';
import { readObjectGroups } from '../src/viewer/fallback.mjs';
import {
  bakeSceneSnapshot,
  decodeG4Pack,
  encodeG4Pack,
  G4PACK_MAGIC,
  G4PACK_SECTION,
  G4PACK_VERSION,
  inspectSceneSnapshot,
  loadSceneSnapshot,
} from '../src/bake/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';
import { canvas, install, log } from './helpers/fake-gpu.mjs';

install();

function makeTwoPartMesh() {
  const left = geom.bevelBox(1.0, 1.2, 1.0, 0);
  const right = geom.bevelBox(0.8, 1.0, 0.8, 0);
  // Shift right box to +X so both materials occupy distinct screen pixels.
  for (let i = 0; i < right.positions.length; i += 3) {
    right.positions[i] += 1.4;
  }
  const merged = geom.mergeMeshes([left, right]);
  const leftCount = left.indices.length;
  const rightCount = right.indices.length;
  return { mesh: merged, leftCount, rightCount };
}

function makeRgbaTex(w, h, r, g, b, a = 255) {
  const rgba = new Uint8Array(w * h * 4);
  for (let i = 0; i < rgba.length; i += 4) {
    rgba[i] = r;
    rgba[i + 1] = g;
    rgba[i + 2] = b;
    rgba[i + 3] = a;
  }
  return { width: w, height: h, rgba, srgb: true };
}

test('g4pack round-trip preserves multi-material arrays, object/mesh groups, layerMask, renderOrder, userData, and pixel/WebGPU parity', async (t) => {
  const scene = createScene('studio');
  scene.userData = { levelId: 'courtyard_01', version: 4, flags: ['baked', 'hero'] };

  const brickMat = { id: 'brick', color: '#b44830', roughness: 0.82, metallic: 0.0 };
  const glassMat = { id: 'glass', color: '#88ccff', transmission: 0.9, roughness: 0.08, ior: 1.5, layer: 'glass' };
  const trimMat = { id: 'trim', color: '#d4af37', metallic: 0.85, roughness: 0.25 };

  const { mesh: houseMesh, leftCount, rightCount } = makeTwoPartMesh();
  const houseGroups = [
    { firstIndex: 0, count: leftCount, materialIndex: 0, id: 'house_walls', name: 'Brick Walls', pickId: 401 },
    { firstIndex: leftCount, count: rightCount, materialIndex: 1, id: 'house_window', name: 'Glass Window', pickId: 402, layer: 'glass' },
  ];
  const origHouse = scene.add('house', houseMesh, [brickMat, glassMat], {
    pos: [-0.6, 0.6, 0],
    groups: houseGroups,
    layerMask: 2,
    renderOrder: 7,
    sharedPickId: true,
    nodeIndex: 3,
    primitiveIndex: 1,
    userData: {
      building: 'cottage',
      floors: 2,
      tags: ['brick', 'glass'],
      nested: { ok: true, score: 9.5 },
    },
  });

  const { mesh: propMesh, leftCount: p0, rightCount: p1 } = makeTwoPartMesh();
  propMesh.depthPrepass = false;
  propMesh.groups = [
    { start: 0, count: p0, materialIndex: 0, id: 'prop_base' },
    { start: p0, count: p1, material: trimMat, id: 'prop_trim', name: 'Gold Trim' },
  ];
  scene.add('trim_prop', propMesh, brickMat, {
    pos: [0, -1.5, -2],
    layerMask: 0,
    renderOrder: -3,
    userData: { hiddenByMask: true },
  });

  const baked = await bakeSceneSnapshot(scene);
  assert.equal(G4PACK_VERSION, 1);
  assert.equal(G4PACK_MAGIC, 'G4PK');
  assert.equal(inspectSceneSnapshot(baked.bytes).version, 1);
  assert.deepEqual(baked.warnings, []);

  const loaded = await loadSceneSnapshot(baked.bytes);
  assert.deepEqual(loaded.warnings, []);
  assert.deepEqual(loaded.scene.userData, scene.userData);
  assert.equal(loaded.scene.objects.length, 2);

  const house = loaded.scene.objects[0];
  assert.equal(house.id, 'house');
  assert.equal(house.layerMask, 2);
  assert.equal(house.renderOrder, 7);
  assert.equal(house.sharedPickId, true);
  assert.equal(house.nodeIndex, 3);
  assert.equal(house.primitiveIndex, 1);
  assert.deepEqual(house.userData, origHouse.userData);

  assert.ok(Array.isArray(house.material), 'multi-material array must hydrate as an Array');
  assert.equal(house.material.length, 2);
  assert.equal(house.material[0].id, 'brick');
  assert.equal(house.material[0].color, '#b44830');
  assert.equal(house.material[1].id, 'glass');
  assert.equal(house.material[1].transmission, 0.9);
  assert.equal(house.material[1].layer, 'glass');
  assert.equal(house.material[0], loaded.scene.materials[house.materialIndex], 'material[0] shares exact scene.materials reference');
  assert.ok(loaded.scene.materials.includes(house.material[1]), 'material[1] shares exact scene.materials reference');

  assert.ok(Array.isArray(house.groups), 'object groups must survive round-trip');
  assert.equal(house.groups.length, 2);
  assert.deepEqual(house.groups, houseGroups);

  const prop = loaded.scene.objects[1];
  assert.equal(prop.layerMask, 0, 'layerMask: 0 must be preserved without falsy drop');
  assert.equal(prop.renderOrder, -3, 'negative renderOrder must be preserved');
  assert.deepEqual(prop.userData, { hiddenByMask: true });
  assert.equal(prop.mesh.depthPrepass, false);
  assert.ok(Array.isArray(prop.mesh.groups), 'mesh.groups must survive round-trip');
  assert.equal(prop.mesh.groups.length, 2);
  assert.equal(prop.mesh.groups[0].start, 0);
  assert.equal(prop.mesh.groups[0].count, p0);
  assert.equal(prop.mesh.groups[1].id, 'prop_trim');
  assert.equal(prop.mesh.groups[1].name, 'Gold Trim');
  assert.equal(prop.mesh.groups[1].material?.id, 'trim');
  assert.ok(loaded.scene.materials.includes(prop.mesh.groups[1].material), 'inline group material must share scene.materials reference');

  // Compare readObjectGroups output between original and loaded scene.
  const origDrawGroups = readObjectGroups(scene, origHouse, 0);
  const loadedDrawGroups = readObjectGroups(loaded.scene, house, 0);
  assert.equal(loadedDrawGroups.length, origDrawGroups.length);
  for (let k = 0; k < origDrawGroups.length; k++) {
    assert.equal(loadedDrawGroups[k].id, origDrawGroups[k].id);
    assert.equal(loadedDrawGroups[k].pickId, origDrawGroups[k].pickId);
    assert.equal(loadedDrawGroups[k].layer, origDrawGroups[k].layer);
    assert.equal(loadedDrawGroups[k].sliceStart, origDrawGroups[k].sliceStart);
    assert.equal(loadedDrawGroups[k].sliceCount, origDrawGroups[k].sliceCount);
    assert.deepEqual(loadedDrawGroups[k].material.color, origDrawGroups[k].material.color);
  }

  // Pixel-exact software render parity for the multi-material object and its layerMask: 2.
  const cam = { eye: [0.2, 1.4, 4.2], target: [0.1, 0.5, 0], up: [0, 1, 0], fovDeg: 45 };
  const imgA = renderSoftware(scene, cam, { width: 64, height: 48, layerMask: 2 });
  const imgB = renderSoftware(loaded.scene, cam, { width: 64, height: 48, layerMask: 2 });
  assert.deepEqual(imgB.rgba, imgA.rgba, 'software render on layerMask 2 must match original scene pixel-for-pixel');
  const imgMask1A = renderSoftware(scene, cam, { width: 64, height: 48, layerMask: 1 });
  const imgMask1B = renderSoftware(loaded.scene, cam, { width: 64, height: 48, layerMask: 1 });
  assert.deepEqual(imgMask1B.rgba, imgMask1A.rgba, 'layerMask 1 camera must hide layerMask 2 object identically after load');
  let maskDiff = 0;
  for (let i = 0; i < imgB.rgba.length; i++) if (imgB.rgba[i] !== imgMask1B.rgba[i]) maskDiff++;
  assert.ok(maskDiff > 50, `expected layerMask 2 house to draw distinct pixels vs layerMask 1, got diff=${maskDiff}`);

  // WebGPU fake-gpu parity: multi-material subRecords, layerMask, renderOrder.
  log.errors.length = 0;
  const r = new WebGpuCinemaRenderer({ msaa: 1, shadows: false, ssao: false });
  await r.init(canvas());
  t.after(() => r.dispose());
  await r.setScene(loaded.scene);
  const rec = r._world.records.byId.get('house');
  assert.ok(rec?.isGroupParent, 'WebGPU live scene must hydrate house as multi-group parent');
  assert.equal(rec.subRecords?.length, 2);
  assert.equal(rec.layerMask, 2);
  assert.equal(rec.renderOrder, 7);
  assert.equal(rec.subRecords[0].id, 'house_walls');
  assert.equal(rec.subRecords[1].id, 'house_window');
  assert.equal(rec.subRecords[1].material.look.layer, 'glass');
  assert.deepEqual(log.errors, []);

  // Second round-trip idempotence.
  const rebaked = await bakeSceneSnapshot(loaded.scene);
  assert.deepEqual(rebaked.warnings, []);
  const reloaded = await loadSceneSnapshot(rebaked.bytes);
  assert.deepEqual(reloaded.warnings, []);
  assert.deepEqual(reloaded.scene.objects[0].groups, houseGroups);
  assert.equal(reloaded.scene.objects[0].layerMask, 2);
  assert.equal(reloaded.scene.objects[0].renderOrder, 7);
  assert.deepEqual(reloaded.scene.objects[0].userData, origHouse.userData);
  assert.equal(reloaded.scene.objects[0].material.length, 2);
  assert.equal(reloaded.scene.objects[0].material[1].id, 'glass');
});

test('g4pack round-trip preserves scatter origins, range/layer metadata, groups, material arrays, userData, and instanceTransforms', async () => {
  const scene = createScene('outdoor');
  const leafMat = { id: 'oak_leaf', color: '#3b6e2d', roughness: 0.75 };
  const barkMat = { id: 'oak_bark', color: '#5b4330', roughness: 0.9 };
  const { mesh: treeMesh, leftCount, rightCount } = makeTwoPartMesh();
  const records = packCompactScatter([
    { pos: [12.5, 0, -24.25], scale: 1.25, tint: [0.8, 1.0, 0.6] },
    { pos: [18.0, 0.5, -31.0], scale: 0.9, tint: [0.6, 0.9, 0.5] },
  ]);
  const translations = new Float32Array([12.5, 0, -24.25, 18.0, 0.5, -31.0]);
  const rotations = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1]);
  const scales = new Float32Array([1.25, 1.25, 1.25, 0.9, 0.9, 0.9]);

  const canopy = scene.addScatter('canopy', treeMesh, leafMat, records, 2, {
    rangeFromOrigin: true,
    minDistance: 12,
    maxDistance: 90,
    leafLighting: true,
    layerMask: 4,
    shadowLayerMask: 1,
    renderOrder: 5,
    floatingAllowed: true,
    nodeIndex: 9,
    userData: { species: 'oak', lod: 0 },
    instanceTransforms: { translations, rotations, scales },
  });
  canopy.origin = [256, 0, -512];

  // Also add a multi-material scatter layer with groups and origin.
  const barkIdx = scene.addMaterial(barkMat);
  const leafIdx = scene.addMaterial(leafMat);
  const shrubGroups = [
    { firstIndex: 0, count: leftCount, materialIndex: 0, id: 'shrub_wood' },
    { firstIndex: leftCount, count: rightCount, materialIndex: 1, id: 'shrub_foliage' },
  ];
  scene.scatterLayers.push({
    id: 'shrubs',
    name: 'Shrubs',
    mesh: treeMesh,
    material: [scene.materials[barkIdx], scene.materials[leafIdx]],
    materialIndex: barkIdx,
    groups: shrubGroups,
    layer: 'opaque',
    records,
    count: 2,
    boundsRadius: 1.5,
    maxDistance: 60,
    rangeFromOrigin: true,
    origin: [-128, 4, 64],
    renderOrder: -1,
    layerMask: 8,
    castShadow: true,
    visible: true,
    userData: { cluster: 'west' },
  });

  const baked = await bakeSceneSnapshot(scene);
  assert.deepEqual(baked.warnings, []);
  const loaded = await loadSceneSnapshot(baked.bytes);
  assert.deepEqual(loaded.warnings, []);
  assert.equal(loaded.scene.scatterLayers.length, 2);

  const sl0 = loaded.scene.scatterLayers[0];
  assert.equal(sl0.id, 'canopy');
  assert.deepEqual(sl0.origin, [256, 0, -512]);
  assert.equal(sl0.rangeFromOrigin, true);
  assert.equal(sl0.minDistance, 12);
  assert.equal(sl0.maxDistance, 90);
  assert.equal(sl0.leafLighting, true);
  assert.equal(sl0.layerMask, 4);
  assert.equal(sl0.shadowLayerMask, 1);
  assert.equal(sl0.renderOrder, 5);
  assert.equal(sl0.floatingAllowed, true);
  assert.equal(sl0.nodeIndex, 9);
  assert.deepEqual(sl0.userData, { species: 'oak', lod: 0 });
  assert.ok(sl0.instanceTransforms, 'instanceTransforms must survive round-trip');
  assert.deepEqual(sl0.instanceTransforms.translations, translations);
  assert.deepEqual(sl0.instanceTransforms.rotations, rotations);
  assert.deepEqual(sl0.instanceTransforms.scales, scales);
  assert.deepEqual(unpackCompactScatter(sl0.records), unpackCompactScatter(records));

  const sl1 = loaded.scene.scatterLayers[1];
  assert.equal(sl1.id, 'shrubs');
  assert.deepEqual(sl1.origin, [-128, 4, 64]);
  assert.equal(sl1.rangeFromOrigin, true);
  assert.equal(sl1.renderOrder, -1);
  assert.equal(sl1.layerMask, 8);
  assert.deepEqual(sl1.userData, { cluster: 'west' });
  assert.ok(Array.isArray(sl1.material), 'scatter material array must survive round-trip');
  assert.equal(sl1.material.length, 2);
  assert.equal(sl1.material[0].id, 'oak_bark');
  assert.equal(sl1.material[1].id, 'oak_leaf');
  assert.deepEqual(sl1.groups, shrubGroups);
});

test('g4pack loader remains backward-compatible with legacy v1 packs missing new optional manifest fields', async () => {
  const scene = createScene('studio');
  const box = geom.bevelBox(1, 1, 1, 0);
  scene.add('cube', box, { id: 'clay', color: '#cc7755', roughness: 0.7 }, { pos: [0, 0.5, 0] });
  scene.addScatter('tufts', geom.sphere(0.2, 8, 6), { id: 'moss', color: '#447733' }, packCompactScatter([{ pos: [1, 0, 0] }]), 1, { maxDistance: 20 });

  const baked = await bakeSceneSnapshot(scene);
  const decoded = await decodeG4Pack(baked.bytes);
  const manifest = JSON.parse(new TextDecoder().decode(decoded.byKind.get(G4PACK_SECTION.MANIFEST)));

  // Strip every new optional field to synthesize a pre-7.6 v1 manifest.
  delete manifest.userData;
  for (const m of manifest.meshes) {
    delete m.groups;
    delete m.depthPrepass;
    delete m.sourceTag;
    delete m.morphTargetNames;
    delete m.userData;
  }
  for (const o of manifest.objects) {
    delete o.groups;
    delete o.materialIndices;
    delete o.layerMask;
    delete o.renderOrder;
    delete o.userData;
    delete o.sharedPickId;
    delete o.nodeIndex;
    delete o.primitiveIndex;
    delete o.sourceMeshIndex;
  }
  for (const sl of manifest.scatterLayers) {
    delete sl.origin;
    delete sl.rangeFromOrigin;
    delete sl.minDistance;
    delete sl.leafLighting;
    delete sl.layerMask;
    delete sl.shadowLayerMask;
    delete sl.renderOrder;
    delete sl.userData;
    delete sl.nodeIndex;
    delete sl.floatingAllowed;
    delete sl.groups;
    delete sl.materialIndices;
    delete sl.instanceTransforms;
  }

  const sections = [];
  for (const [kind, bytes] of decoded.byKind.entries()) {
    sections.push({ kind, bytes: kind === G4PACK_SECTION.MANIFEST ? new TextEncoder().encode(JSON.stringify(manifest)) : bytes });
  }
  const legacyPack = await encodeG4Pack(sections);
  assert.equal(inspectSceneSnapshot(legacyPack.bytes).version, 1);

  const loaded = await loadSceneSnapshot(legacyPack.bytes);
  assert.deepEqual(loaded.warnings, []);
  assert.equal(loaded.scene.objects.length, 1);
  assert.equal(loaded.scene.objects[0].id, 'cube');
  assert.equal(loaded.scene.objects[0].material, loaded.scene.materials[0]);
  assert.equal(loaded.scene.objects[0].groups, undefined);
  assert.equal(loaded.scene.objects[0].layerMask, undefined);
  assert.equal(loaded.scene.objects[0].renderOrder, undefined);
  assert.equal(loaded.scene.objects[0].userData, undefined);
  assert.equal(loaded.scene.scatterLayers.length, 1);
  assert.equal(loaded.scene.scatterLayers[0].id, 'tufts');
  assert.equal(loaded.scene.scatterLayers[0].origin, undefined);

  const img = renderSoftware(loaded.scene, { eye: [0, 1.2, 3.5], target: [0, 0.5, 0], up: [0, 1, 0], fovDeg: 45 }, { width: 32, height: 24 });
  assert.equal(img.rgba.length, 32 * 24 * 4);
});

test('g4pack bake emits explicit warnings (warnings[] and onWarning) for unserializable values instead of silently dropping them', async () => {
  class RuntimeHandle {
    constructor(id) { this.handleId = id; }
  }

  const scene = createScene({
    preset: 'studio',
    onSkyChange: () => {},
  });

  const liveVideoEl = { tagName: 'VIDEO', readyState: 4, videoWidth: 1280, videoHeight: 720, play() {} };
  const liveCanvasEl = { tagName: 'CANVAS', width: 64, height: 64, getContext() { return null; } };
  const iridTex = makeRgbaTex(2, 2, 12, 200, 34, 255);

  const videoMat = {
    id: 'tv_screen',
    color: '#ffffff',
    baseColorTexture: liveVideoEl,
    iridescenceThicknessTexture: iridTex,
    onBind: () => {},
  };
  const procMat = defineMaterial('proc_brick', (f) => ({ color: f.vec3(0.7, 0.3, 0.2), roughness: 0.6 }));

  const userData = {
    validLabel: 'keep-me',
    nestedValid: { count: 3 },
    onClick: () => 'clicked',
    secretSym: Symbol('sym'),
    bigId: 42n,
    lookupMap: new Map([['k', 1]]),
    physicsHandle: new RuntimeHandle(7),
  };
  userData.selfRef = userData;

  scene.add('tv', geom.bevelBox(1, 0.6, 0.1, 0), videoMat, {
    userData,
    layerMask: 3,
    renderOrder: 2,
  });
  scene.add('wall', geom.bevelBox(2, 2, 0.2, 0), procMat, { pos: [0, 0, -1] });
  scene.addLight({
    type: 'spot',
    pos: [0, 3, 2],
    dir: [0, -1, -0.5],
    intensity: 20,
    cookie: liveCanvasEl,
  });

  const cbWarnings = [];
  const baked = await bakeSceneSnapshot(scene, { onWarning: (msg) => cbWarnings.push(msg) });

  assert.deepEqual(cbWarnings, baked.warnings, 'onWarning callback must receive every bake warning');
  const joined = baked.warnings.join('\n');
  assert.match(joined, /onClick.*function/i, 'must warn on function in userData');
  assert.match(joined, /secretSym.*symbol/i, 'must warn on symbol in userData');
  assert.match(joined, /bigId.*BigInt/i, 'must warn on BigInt in userData');
  assert.match(joined, /lookupMap.*Map/i, 'must warn on Map handle in userData');
  assert.match(joined, /physicsHandle.*RuntimeHandle/i, 'must warn on custom class handle in userData');
  assert.match(joined, /selfRef.*circular/i, 'must warn on circular reference in userData');
  assert.match(joined, /baseColorTexture.*(?:HTMLVideoElement|video|live)/i, 'must warn on live DOM video texture');
  assert.match(joined, /fieldGraph/i, 'must warn on stripped procedural fieldGraph');
  assert.match(joined, /cookie.*(?:Canvas|live)/i, 'must warn on live DOM canvas light cookie');
  assert.match(joined, /onSkyChange.*function/i, 'must warn on function in environment');
  assert.match(joined, /onBind.*function/i, 'must warn on function in material');

  const loaded = await loadSceneSnapshot(baked.bytes);
  const tv = loaded.scene.objects[0];
  assert.deepEqual(tv.userData, { validLabel: 'keep-me', nestedValid: { count: 3 } });
  assert.equal(tv.material.baseColorTexture, undefined, 'unserializable live video texture should not hydrate as an empty stub');
  assert.ok(tv.material.iridescenceThicknessTexture?.rgba instanceof Uint8Array, 'iridescenceThicknessTexture must round-trip via texture slab');
  assert.deepEqual(tv.material.iridescenceThicknessTexture.rgba, iridTex.rgba);
});

test('g4pack round-trip preserves serializable light cookies, style faceShadowMap, and CSR skin/morph mesh buffers', async () => {
  const scene = createScene('studio');
  const cookieTex = makeRgbaTex(4, 4, 255, 220, 180, 255);
  const faceMapTex = makeRgbaTex(2, 2, 90, 120, 150, 255);
  scene.style = { mode: 'toon', bands: 3, faceShadowMap: faceMapTex };
  scene.addLight({
    type: 'spot',
    pos: [0, 4, 2],
    dir: [0, -1, 0],
    intensity: 15,
    cookie: cookieTex,
    cookieIntensity: 0.85,
  });

  const mesh = geom.bevelBox(1, 1, 1, 0);
  mesh.skinOffsets = new Uint32Array(mesh.vertexCount + 1);
  for (let i = 0; i <= mesh.vertexCount; i++) mesh.skinOffsets[i] = i;
  mesh.skinJointIds = new Uint32Array(mesh.vertexCount).fill(0);
  mesh.skinJointWeights = new Float32Array(mesh.vertexCount).fill(1);
  mesh.morphOffsets = new Uint32Array(mesh.vertexCount + 1);
  mesh.morphOffsets[mesh.vertexCount] = 1;
  mesh.morphTargetIds = new Uint32Array([0]);
  mesh.morphPosDeltas = new Float32Array([0, 0.25, 0]);
  mesh.morphTargetNames = ['smile'];
  scene.add('rigged', mesh, { id: 'skin_mat', color: '#ddccbb' });

  const baked = await bakeSceneSnapshot(scene);
  assert.deepEqual(baked.warnings, []);
  const loaded = await loadSceneSnapshot(baked.bytes);
  assert.deepEqual(loaded.warnings, []);

  assert.ok(loaded.scene.lights[0].cookie?.rgba instanceof Uint8Array);
  assert.deepEqual(loaded.scene.lights[0].cookie.rgba, cookieTex.rgba);
  assert.equal(loaded.scene.lights[0].cookieIntensity, 0.85);
  assert.ok(loaded.scene.style.faceShadowMap?.rgba instanceof Uint8Array);
  assert.deepEqual(loaded.scene.style.faceShadowMap.rgba, faceMapTex.rgba);

  const lm = loaded.scene.objects[0].mesh;
  assert.deepEqual(lm.skinOffsets, mesh.skinOffsets);
  assert.deepEqual(lm.skinJointIds, mesh.skinJointIds);
  assert.deepEqual(lm.skinJointWeights, mesh.skinJointWeights);
  assert.deepEqual(lm.morphOffsets, mesh.morphOffsets);
  assert.deepEqual(lm.morphTargetIds, mesh.morphTargetIds);
  assert.deepEqual(lm.morphPosDeltas, mesh.morphPosDeltas);
  assert.deepEqual(lm.morphTargetNames, ['smile']);
});
