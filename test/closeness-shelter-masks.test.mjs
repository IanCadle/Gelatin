import test from 'node:test';
import assert from 'node:assert/strict';

import * as fieldPub from '../src/field/public.mjs';
import * as bakePub from '../src/bake/public.mjs';
import { createScene } from '../src/core/index.mjs';
import { defineMaterial, vec3, float } from '../src/field/index.mjs';
import { bakeSceneSnapshot, loadSceneSnapshot, G4PACK_VERSION } from '../src/bake/index.mjs';
import { bevelBox, plane } from '../src/geom/shapes.mjs';
import { renderSoftware } from '../src/viewer/software.mjs';
import { buildCustomFieldPbrWgsl } from '../src/gpu/extra-shaders.mjs';
import { buildCdlodTerrainFieldWgsl } from '../src/gpu/terrain-cdlod.mjs';
import { compileMeshletFieldEval } from '../src/meshlet/stats.mjs';
import { patchPreSkinVertexScalarWgsl } from '../src/gpu/pre-skin.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';
import { install, canvas, log } from './helpers/fake-gpu.mjs';

/** Build a generic architectural overhang + resting stone block + scattered meadow foliage scene. */
function makeOverhangBlockScene(opts = {}) {
  const groundMesh = plane(12, 12, 24, 24);
  const roofMesh = bevelBox(4.6, 0.25, 8.0, 0.01, 1);
  const backWallMesh = bevelBox(0.3, 2.8, 8.0, 0.01, 1);
  const blockMesh = bevelBox(1.2, 1.2, 1.2, 0.01, 1);
  const bushMesh = bevelBox(0.6, 0.8, 0.6, 0.01, 1);
  const grassBladeMesh = bevelBox(0.08, 0.5, 0.08, 0.01, 1);

  const groundMat = opts.groundMaterial ?? { color: [0.55, 0.54, 0.52], roughness: 0.85 };
  const objects = [
    { id: 'ground', mesh: groundMesh, material: groundMat, transform: { pos: [0, 0, 0] } },
    { id: 'overhang_roof', mesh: roofMesh, material: { color: [0.45, 0.44, 0.42], roughness: 0.8 }, transform: { pos: [-2.8, 2.6, 0] } },
    { id: 'back_wall', mesh: backWallMesh, material: { color: [0.5, 0.48, 0.45], roughness: 0.85 }, transform: { pos: [-5.1, 1.4, 0] } },
    { id: 'stone_block', mesh: blockMesh, material: { color: [0.42, 0.42, 0.40], roughness: 0.85 }, transform: { pos: [2.5, 0.6, 0] } },
  ];

  if (opts.includeFoliage !== false) {
    // Cutout / wind-swaying foliage object positioned on open ground away from solid walls & blocks.
    objects.push({
      id: 'meadow_bush',
      mesh: bushMesh,
      material: { color: [0.22, 0.48, 0.18], roughness: 0.75, alphaCutoff: 0.45, wind: 0.35 },
      transform: { pos: [0.0, 0.4, 3.0] },
    });
    objects.push({
      id: 'meadow_ferns',
      mesh: bushMesh,
      contactOccluder: false,
      material: { color: [0.20, 0.46, 0.16], roughness: 0.8 },
      transform: { pos: [0.0, 0.4, -3.5] },
    });
  }

  // Scattered meadow grass instances around (0, 0, 3.0) and (4.0, 0, 3.5).
  const scatterInstances = [];
  for (let gx = -1; gx <= 1; gx++) {
    for (let gz = -1; gz <= 1; gz++) {
      scatterInstances.push({ pos: [gx * 0.25, 0.25, 3.0 + gz * 0.25], scale: 1 });
      scatterInstances.push({ pos: [4.0 + gx * 0.25, 0.25, 3.5 + gz * 0.25], scale: 1 });
    }
  }

  return {
    objects,
    scatterLayers: opts.includeFoliage !== false ? [{
      id: 'meadow_grass',
      mesh: grassBladeMesh,
      material: { color: [0.24, 0.5, 0.18], roughness: 0.8, wind: 0.4, leafLighting: true },
      instances: scatterInstances,
    }] : [],
    lights: [
      { type: 'point', pos: [-2.5, 2.1, 0], color: [1.0, 0.9, 0.75], intensity: 14, range: 12 },
    ],
    environment: {
      preset: 'outdoor',
      sunDir: [0.4, 0.8, 0.3],
      sunIntensity: 3.0,
      ambientIntensity: 0.6,
    },
  };
}

/** Find the ground vertex closest to (x, z) and return decoded [sceneAO, contactProximity, rainShelter]. */
function sampleGroundMasksNear(mesh, tx, tz) {
  const pos = mesh.positions;
  const sm = mesh.surfaceMasks;
  assert.ok(sm && sm.length >= (pos.length / 3) * 4, 'expected mesh.surfaceMasks Uint8Array(vc * 4)');
  const vc = (pos.length / 3) | 0;
  let best = -1;
  let bestD2 = Infinity;
  for (let v = 0; v < vc; v++) {
    const dx = pos[v * 3] - tx;
    const dz = pos[v * 3 + 2] - tz;
    const d2 = dx * dx + dz * dz;
    if (d2 < bestD2) { bestD2 = d2; best = v; }
  }
  assert.ok(best >= 0, 'ground mesh must have vertices');
  return {
    index: best,
    dist: Math.sqrt(bestD2),
    x: pos[best * 3],
    z: pos[best * 3 + 2],
    sceneAO: sm[best * 4] / 255,
    contactProximity: sm[best * 4 + 1] / 255,
    rainShelter: sm[best * 4 + 2] / 255,
  };
}

test('4.6 public exports: sceneAO, contactProximity, rainShelter & bakeSurfaceMasks exist', () => {
  assert.ok(fieldPub.sceneAO, 'sceneAO should be exported from @gelatin/engine/field');
  assert.ok(fieldPub.contactProximity, 'contactProximity should be exported from @gelatin/engine/field');
  assert.ok(fieldPub.rainShelter, 'rainShelter should be exported from @gelatin/engine/field');
  assert.equal(typeof bakePub.bakeSurfaceMasks, 'function', 'bakeSurfaceMasks should be exported from @gelatin/engine/bake');
  assert.equal(typeof WebGpuCinemaRenderer.prototype.bakeSurfaceMasks, 'function', 'renderer.bakeSurfaceMasks should exist');
});

test('4.6 defineMaterial inputs: unbaked neutral defaults and zero overhead when unused', () => {
  const maskMat = defineMaterial(({ sceneAO, contactProximity, rainShelter }) => ({
    color: vec3(sceneAO, contactProximity, rainShelter),
    roughness: float(0.8),
  }));
  const fg = maskMat.fieldGraph;
  assert.ok(fg?.wgsl && fg?.glsl && fg?.cpu, 'mask material should compile to WGSL, GLSL, and CPU JS');

  // Unbaked neutral defaults: sceneAO = 1, contactProximity = 1, rainShelter = 0.
  const neutral = fg.cpu({ pos: [0, 0, 0], normal: [0, 1, 0], uv: [0.5, 0.5] });
  assert.equal(neutral.color[0], 1, 'unbaked sceneAO default must be 1.0');
  assert.equal(neutral.color[1], 1, 'unbaked contactProximity default must be 1.0');
  assert.equal(neutral.color[2], 0, 'unbaked rainShelter default must be 0.0');

  // Custom values pass straight through CPU evaluation.
  const custom = fg.cpu({ pos: [0, 0, 0], normal: [0, 1, 0], uv: [0.5, 0.5], sceneAO: 0.35, contactProximity: 0.2, rainShelter: 0.9 });
  assert.ok(Math.abs(custom.color[0] - 0.35) < 1e-5);
  assert.ok(Math.abs(custom.color[1] - 0.2) < 1e-5);
  assert.ok(Math.abs(custom.color[2] - 0.9) < 1e-5);

  // WGSL / GLSL include mask inputs ONLY when referenced.
  assert.match(fg.wgsl, /\bsceneAO\s*:\s*f32\b/);
  assert.match(fg.wgsl, /\bcontactProximity\s*:\s*f32\b/);
  assert.match(fg.wgsl, /\brainShelter\s*:\s*f32\b/);
  assert.match(fg.glsl, /\bfloat\s+sceneAO\b/);
  assert.match(fg.glsl, /\bfloat\s+contactProximity\b/);
  assert.match(fg.glsl, /\bfloat\s+rainShelter\b/);

  // Unused materials incur ZERO extra G4FieldInput fields or vertex attributes!
  const plainMat = defineMaterial(({ uv }) => ({
    color: vec3(uv.x, uv.y, 0.5),
    roughness: float(0.5),
  }));
  assert.doesNotMatch(plainMat.fieldGraph.wgsl, /\b(sceneAO|contactProximity|rainShelter)\b/);
  assert.doesNotMatch(plainMat.fieldGraph.glsl, /\b(sceneAO|contactProximity|rainShelter)\b/);
  const plainMeshWgsl = buildCustomFieldPbrWgsl(plainMat.fieldGraph.wgsl, 'mesh');
  assert.doesNotMatch(plainMeshWgsl, /\bsMask\b/);

  // Mesh / skinned field shaders wire sMask vertex attribute; scatter / terrain / meshlet supply neutral defaults.
  const meshWgsl = buildCustomFieldPbrWgsl(fg.wgsl, 'mesh');
  const skinnedWgsl = buildCustomFieldPbrWgsl(fg.wgsl, 'skinned');
  const scatterWgsl = buildCustomFieldPbrWgsl(fg.wgsl, 'scatter');
  const terrainWgsl = buildCdlodTerrainFieldWgsl(maskMat);
  const meshletEval = compileMeshletFieldEval(fg);
  assert.match(meshWgsl, /@location\(8\)\s*sMask\s*:\s*vec4f/);
  assert.match(skinnedWgsl, /@location\(9\)\s*sMask\s*:\s*vec4f/);
  assert.doesNotMatch(scatterWgsl, /sMask/);
  assert.doesNotMatch(terrainWgsl, /sMask/);
  assert.ok(meshletEval.body.includes('1.0') && meshletEval.body.includes('0.0'));

  // PreSkin vertexScalar + surfaceMasks coexist at distinct @location(7) and @location(8)!
  const bothMat = defineMaterial(({ vertexScalar, sceneAO, contactProximity, rainShelter }) => ({
    color: vec3(sceneAO, contactProximity, rainShelter.add(vertexScalar)),
    roughness: float(0.6),
  }));
  const bothMeshWgsl = buildCustomFieldPbrWgsl(bothMat.fieldGraph.wgsl, 'mesh');
  const patchedPreSkin = patchPreSkinVertexScalarWgsl(bothMeshWgsl);
  assert.ok(patchedPreSkin, 'patchPreSkinVertexScalarWgsl should patch combined vertexScalar + surfaceMasks shader');
  assert.match(patchedPreSkin, /@location\(7\)vScalar:f32/);
  assert.match(patchedPreSkin, /@location\(8\)sMask:vec4f/);

  // Imperative Region-SSA control-flow defineMaterial also supports all 3 masks.
  const cfMat = defineMaterial(({ If, Var, sceneAO, contactProximity, rainShelter }) => {
    const out = Var(vec3(sceneAO, contactProximity, rainShelter), 'out');
    If(rainShelter.gt(0.5), () => {
      out.assign(vec3(0.2, 0.3, 0.9));
    });
    return { color: out, roughness: float(0.7) };
  });
  assert.deepEqual(cfMat.fieldGraph.cpu({ pos: [0, 0, 0], normal: [0, 1, 0], uv: [0, 0] }).color, [1, 1, 0]);
  assert.deepEqual(cfMat.fieldGraph.cpu({ pos: [0, 0, 0], normal: [0, 1, 0], uv: [0, 0], rainShelter: 0.8 }).color, [0.2, 0.3, 0.9]);
});

test('4.6 bakeSurfaceMasks: overhang shelter, AO, stone block contactProximity, and plant exclusion', async () => {
  const scene = makeOverhangBlockScene();
  const progressEvents = [];
  const res = await bakePub.bakeSurfaceMasks(scene, {
    backend: 'cpu',
    samples: 64,
    aoRadius: 4.0,
    maxContactDist: 1.0,
    rainAngleDeg: 15,
    onProgress: (ev) => progressEvents.push(ev),
  });

  assert.equal(res.backend, 'cpu');
  assert.ok(res.entries.length >= 4, 'all static solid meshes should receive baked masks');
  assert.ok(progressEvents.length >= 2, 'onProgress should fire during and at end of bake');
  assert.equal(progressEvents[progressEvents.length - 1].fraction, 1);

  const ground = scene.objects.find((o) => o.id === 'ground');
  const underOverhang = sampleGroundMasksNear(ground.mesh, -3.5, 0.0);
  const nearBackWall = sampleGroundMasksNear(ground.mesh, -4.5, 0.0);
  const openSky = sampleGroundMasksNear(ground.mesh, 4.5, 3.5);
  const nearBlock = sampleGroundMasksNear(ground.mesh, 1.85, 0.0);
  const midBlock = sampleGroundMasksNear(ground.mesh, 1.4, 0.0);
  const farFromSolids = sampleGroundMasksNear(ground.mesh, 0.0, 0.0);
  const underCutoutBush = sampleGroundMasksNear(ground.mesh, 0.0, 3.0);
  const underNonContactPlant = sampleGroundMasksNear(ground.mesh, 0.0, -3.5);

  // 1. rainShelter: sheltered under overhang (~1), dry/open outside (~0)
  assert.ok(underOverhang.rainShelter > 0.85, `expected rainShelter > 0.85 under overhang, got ${underOverhang.rainShelter}`);
  assert.ok(openSky.rainShelter < 0.15, `expected rainShelter < 0.15 in open sky, got ${openSky.rainShelter}`);

  // 2. sceneAO: occluded near back wall + overhang (< 0.65), open in open sky (> 0.85)
  assert.ok(nearBackWall.sceneAO < 0.65, `expected sceneAO < 0.65 near overhang corner, got ${nearBackWall.sceneAO}`);
  assert.ok(openSky.sceneAO > 0.85, `expected sceneAO > 0.85 in open sky, got ${openSky.sceneAO}`);
  assert.ok(underOverhang.sceneAO < openSky.sceneAO - 0.2, `overhang AO (${underOverhang.sceneAO}) should be clearly lower than open sky (${openSky.sceneAO})`);

  // 3. contactProximity: small near resting stone block (~0), mid-range at ~0.5 m, ~1.0 far away
  assert.ok(nearBlock.contactProximity < 0.30, `expected contactProximity < 0.30 next to stone block (at x=${nearBlock.x}), got ${nearBlock.contactProximity}`);
  assert.ok(midBlock.contactProximity > nearBlock.contactProximity + 0.15, `expected mid-distance (${midBlock.contactProximity}) > near-block (${nearBlock.contactProximity})`);
  assert.ok(midBlock.contactProximity < 0.85, `expected mid-distance (${midBlock.contactProximity}) < 0.85 at ~0.5 m from block`);
  assert.ok(farFromSolids.contactProximity > 0.90, `expected contactProximity > 0.90 away from solids, got ${farFromSolids.contactProximity}`);

  // 4. Plant / foliage exclusion: scattered meadow grass, cutout wind bushes, and contactOccluder:false plants MUST NOT reduce contactProximity!
  assert.ok(underCutoutBush.contactProximity > 0.90, `cutout wind bush + scatter grass must NOT lower contactProximity, got ${underCutoutBush.contactProximity}`);
  assert.ok(underNonContactPlant.contactProximity > 0.90, `contactOccluder:false plant must NOT lower contactProximity, got ${underNonContactPlant.contactProximity}`);
  assert.ok(openSky.contactProximity > 0.90, `scattered meadow grass at openSky must NOT lower contactProximity, got ${openSky.contactProximity}`);
});

test('4.6 software renderer reflects neutral defaults before bake and baked masks after bake', async () => {
  const mat = defineMaterial(({ sceneAO, contactProximity, rainShelter }) => ({
    color: vec3(sceneAO, contactProximity, rainShelter),
    roughness: float(0.95),
    emissive: vec3(sceneAO, contactProximity, rainShelter),
  }));
  const scene = makeOverhangBlockScene({ groundMaterial: mat, includeFoliage: false });
  scene.lights = [];
  const camOverhang = {
    eye: [-3.0, 1.8, 4.2],
    target: [-3.0, 0.0, 0.0],
    fovDeg: 50,
    near: 0.1,
    far: 50,
  };
  const camBlock = {
    eye: [0.5, 2.2, 2.2],
    target: [1.85, 0.0, 0.0],
    fovDeg: 50,
    near: 0.1,
    far: 50,
  };
  const beforeOverhang = renderSoftware(scene, camOverhang, { width: 80, height: 60, aov: 'albedo' });
  const beforeBlock = renderSoftware(scene, camBlock, { width: 80, height: 60, aov: 'albedo' });
  await bakePub.bakeSurfaceMasks(scene, { backend: 'cpu', samples: 48 });
  const afterOverhang = renderSoftware(scene, camOverhang, { width: 80, height: 60, aov: 'albedo' });
  const afterBlock = renderSoftware(scene, camBlock, { width: 80, height: 60, aov: 'albedo' });

  const avgRegion = (img, x0, x1, y0, y1) => {
    let r = 0, g = 0, b = 0, n = 0;
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        const o = (y * img.width + x) * 4;
        r += img.rgba[o]; g += img.rgba[o + 1]; b += img.rgba[o + 2]; n++;
      }
    }
    return [r / n, g / n, b / n];
  };

  // Before bake: ground has neutral (1, 1, 0) -> blue channel near 0 compared to after bake under overhang!
  const beforeSheltered = avgRegion(beforeOverhang, 25, 55, 34, 52);
  const afterSheltered = avgRegion(afterOverhang, 25, 55, 34, 52);
  assert.ok(afterSheltered[2] > beforeSheltered[2] + 120, `expected sheltered floor blue channel (rainShelter) to jump after bake: before=${beforeSheltered[2].toFixed(1)}, after=${afterSheltered[2].toFixed(1)}`);

  // Right beside the resting stone block seam: green channel (contactProximity) drops strongly from neutral 255!
  const beforeSeam = avgRegion(beforeBlock, 30, 44, 28, 38);
  const afterSeam = avgRegion(afterBlock, 30, 44, 28, 38);
  assert.ok(afterSeam[1] < beforeSeam[1] - 40, `expected near-block floor green channel (contactProximity) to drop strongly after bake: before=${beforeSeam[1].toFixed(1)}, after=${afterSeam[1].toFixed(1)}`);
});

test('4.6 coexistence with 4.5 vertexIrradiance + .g4pack Section 10 round-trip (standalone & combined)', async () => {
  // A. Standalone surfaceMasks round-trip (MUST NOT clobber mesh.attributes or force vertexIrradiance!)
  const sceneA = makeOverhangBlockScene({ includeFoliage: false });
  const groundA = sceneA.objects.find((o) => o.id === 'ground');
  const origAttrsA = groundA.mesh.attributes ? new Float32Array(groundA.mesh.attributes) : null;

  await bakePub.bakeSurfaceMasks(sceneA, { backend: 'cpu', samples: 32 });
  assert.ok(groundA.mesh.surfaceMasks instanceof Uint8Array);
  assert.notEqual(groundA.material.vertexIrradiance, true, 'standalone bakeSurfaceMasks must not enable vertexIrradiance');
  if (origAttrsA) {
    assert.deepEqual(Array.from(groundA.mesh.attributes), Array.from(origAttrsA));
  }

  const snapA = await bakeSceneSnapshot(sceneA);
  assert.equal(G4PACK_VERSION, 1, 'G4PACK_VERSION must remain 1');
  const loadedA = await loadSceneSnapshot(snapA.bytes);
  const loadedGroundA = loadedA.scene.objects.find((o) => o.id === 'ground');
  assert.ok(loadedGroundA.mesh.surfaceMasks instanceof Uint8Array, 'standalone surfaceMasks must restore from .g4pack Section 10');
  assert.deepEqual(Array.from(loadedGroundA.mesh.surfaceMasks), Array.from(groundA.mesh.surfaceMasks));
  assert.notEqual(loadedGroundA.material?.vertexIrradiance, true, 'standalone masks load must not enable vertexIrradiance');

  // B. Combined 4.5 bakeLighting(..., { masks: true }) round-trip on the SAME mesh (ZERO collision!)
  const sceneB = makeOverhangBlockScene({ includeFoliage: false });
  const combined = await bakePub.bakeLighting(sceneB, {
    backend: 'cpu',
    samples: 24,
    bounces: 2,
    masks: true,
  });
  const groundB = sceneB.objects.find((o) => o.id === 'ground');
  assert.equal(groundB.material.vertexIrradiance, true, '4.5 vertexIrradiance must be active');
  assert.ok(groundB.mesh.attributes instanceof Float32Array, '4.5 mesh.attributes must be populated');
  assert.ok(groundB.mesh.attributes[3] <= -1.0, '4.5 attr.w skyVis encoding must be preserved');
  assert.ok(groundB.mesh.surfaceMasks instanceof Uint8Array, '4.6 mesh.surfaceMasks must coexist on same mesh');
  assert.ok(combined.entries.some((e) => e.vertexMasks instanceof Uint8Array), 'combined bakeLighting entries should carry vertexMasks');

  const snapB = await bakeSceneSnapshot(sceneB);
  const loadedB = await loadSceneSnapshot(snapB.bytes);
  const loadedGroundB = loadedB.scene.objects.find((o) => o.id === 'ground');
  assert.equal(loadedGroundB.material?.vertexIrradiance, true, 'combined .g4pack load must restore vertexIrradiance');
  assert.ok(loadedGroundB.mesh.attributes instanceof Float32Array);
  assert.ok(loadedGroundB.mesh.surfaceMasks instanceof Uint8Array);
  assert.deepEqual(Array.from(loadedGroundB.mesh.surfaceMasks), Array.from(groundB.mesh.surfaceMasks));
  assert.ok(Math.abs(loadedGroundB.mesh.attributes[3] - groundB.mesh.attributes[3]) < 1e-3);
});

test('4.6 shared-mesh cloning, region filter, and AbortSignal cancellation', async () => {
  const sharedPlane = plane(2, 2, 4, 4);
  const roofMesh = bevelBox(4, 0.25, 4, 0.01, 1);
  const scene = {
    objects: [
      { id: 'sheltered_tile', mesh: sharedPlane, material: { color: [0.5, 0.5, 0.5] }, transform: { pos: [-4, 0, 0] } },
      { id: 'open_tile', mesh: sharedPlane, material: { color: [0.5, 0.5, 0.5] }, transform: { pos: [4, 0, 0] } },
      { id: 'canopy', mesh: roofMesh, material: { color: [0.4, 0.4, 0.4] }, transform: { pos: [-4, 2.0, 0] } },
    ],
    environment: { preset: 'outdoor' },
  };

  // Abort before bake mutates nothing.
  const ac = new AbortController();
  ac.abort();
  await assert.rejects(() => bakePub.bakeSurfaceMasks(scene, { backend: 'cpu', signal: ac.signal }));
  assert.equal(scene.objects[0].mesh, sharedPlane);
  assert.equal(sharedPlane.surfaceMasks, undefined);

  // Region filter restricts baking to matching objects only.
  const regRes = await bakePub.bakeSurfaceMasks(scene, {
    backend: 'cpu',
    samples: 16,
    region: { min: [-6, -1, -3], max: [-2, 3, 3] },
    apply: false,
  });
  assert.ok(regRes.entries.some((e) => e.objectId === 'sheltered_tile'));
  assert.ok(!regRes.entries.some((e) => e.objectId === 'open_tile'), 'region filter should exclude open_tile');

  // Baking with cloneSharedMeshes (default true) clones and gives distinct shelter values.
  await bakePub.bakeSurfaceMasks(scene, { backend: 'cpu', samples: 32 });
  assert.notEqual(scene.objects[0].mesh, scene.objects[1].mesh, 'shared meshes should be cloned per object');
  const s0 = sampleGroundMasksNear(scene.objects[0].mesh, 0, 0);
  const s1 = sampleGroundMasksNear(scene.objects[1].mesh, 0, 0);
  assert.ok(s0.rainShelter > 0.85, `sheltered tile should have rainShelter > 0.85, got ${s0.rainShelter}`);
  assert.ok(s1.rainShelter < 0.15, `open tile should have rainShelter < 0.15, got ${s1.rainShelter}`);
});

test('4.6 WebGpuCinemaRenderer: lazy surfaceMasksBuffer, GPU compute cs_bake_masks dispatch, and slot binding', async () => {
  install();
  log.errors.length = 0;
  const maskMat = defineMaterial(({ sceneAO, contactProximity, rainShelter }) => ({
    color: vec3(sceneAO, contactProximity, rainShelter),
    roughness: float(0.8),
  }));
  const scene = makeOverhangBlockScene({ groundMaterial: maskMat });
  const renderer = new WebGpuCinemaRenderer({ msaa: 1, shadows: false });
  await renderer.init(canvas(128, 96));
  await renderer.setScene(scene);
  await renderer.whenReady();

  // Unbaked scene without surfaceMasks lazily allocates neutral surfaceMasksBuffer when mask pipeline draws.
  assert.equal(renderer._world.surfaceMasksBuffer, null, 'surfaceMasksBuffer must remain null before mask draw or mask upload');
  const cam = { eye: [0, 3, 6], target: [0, 0, 0], fovDeg: 50, near: 0.1, far: 50 };
  renderer.render(cam, 0, { force: true });
  assert.ok(renderer._world.surfaceMasksBuffer, 'mask-reading defineMaterial pipeline should lazily allocate neutral surfaceMasksBuffer');

  // GPU compute bakeSurfaceMasks dispatches cs_bake_masks cleanly with <= 8 storage buffers!
  const gpuRes = await renderer.bakeSurfaceMasks({ backend: 'gpu', samples: 16 });
  assert.equal(gpuRes.backend, 'gpu');
  assert.ok(gpuRes.entries.length >= 4);

  renderer.render(cam, 0.016, { force: true });
  assert.deepEqual(log.errors, [], `WebGPU fake-gpu errors: ${log.errors.join('; ')}`);
  renderer.dispose();
});

test('4.6 createScene().add({ contactOccluder: false }) and SsssPass msaa:4 (ordinary + preSkin) reading surface masks', async () => {
  // 1. createScene().add preserves contactOccluder: false with zero unknown-key warnings!
  const warnings = [];
  const origWarn = console.warn;
  console.warn = (...a) => warnings.push(a.map(String).join(' '));
  try {
    const sc = createScene();
    sc.add('ground', plane(8, 8, 16, 16), { color: [0.5, 0.5, 0.5] });
    sc.add('ferns', bevelBox(0.8, 0.8, 0.8, 0.01, 1), { color: [0.2, 0.5, 0.2] }, { pos: [0, 0.4, 0], contactOccluder: false });
    assert.equal(sc.objects[1].contactOccluder, false, 'scene.add must retain contactOccluder: false');
    assert.ok(!warnings.some((w) => /contactOccluder/.test(w)), `unexpected contactOccluder warning: ${warnings.join('; ')}`);
    await bakePub.bakeSurfaceMasks(sc, { backend: 'cpu', samples: 32 });
    const underFerns = sampleGroundMasksNear(sc.objects[0].mesh, 0, 0);
    assert.ok(underFerns.contactProximity > 0.90, `contactOccluder: false via scene.add must be excluded, got ${underFerns.contactProximity}`);
  } finally {
    console.warn = origWarn;
  }

  // 2. SsssPass under msaa: 4 renders ordinary AND skinned/preSkin defineMaterial({ ssss: true }) reading sceneAO/contactProximity with 0 errors!
  install();
  log.errors.length = 0;
  const skinMat = defineMaterial(({ sceneAO, contactProximity }) => ({
    color: vec3(sceneAO, contactProximity, float(0.6)),
    roughness: float(0.5),
    sss: float(0.8),
  }), { ssss: true });

  const skinMesh = bevelBox(0.6, 0.6, 0.6, 0.02, 1);
  const vc = skinMesh.vertexCount;
  skinMesh.joints = new Uint16Array(vc * 4);
  skinMesh.weights = new Float32Array(vc * 4);
  for (let i = 0; i < vc; i++) skinMesh.weights[i * 4] = 1;
  const idMat = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

  const ssssScene = {
    objects: [
      { id: 'skin_rigid', mesh: bevelBox(0.8, 0.8, 0.8, 0.02, 1), material: skinMat, transform: { pos: [-1, 0.5, 0] } },
      { id: 'skin_rigged', mesh: skinMesh, material: skinMat, skinIndex: 0, transform: { pos: [1, 0.5, 0] } },
    ],
    skins: [{ id: 'rig0', jointMatrices: idMat }],
    environment: { preset: 'studio' },
  };
  const r = new WebGpuCinemaRenderer({ msaa: 4, shadows: false });
  await r.init(canvas(128, 96));
  await r.setScene(ssssScene);
  await r.whenReady();
  const cam = { eye: [0, 1, 4], target: [0, 0.5, 0], fovDeg: 50, near: 0.1, far: 50 };
  // Render ordinary + regular skinned path under msaa: 4
  r.render(cam, 0, { force: true });
  // Enable PreSkin and render again under msaa: 4
  await r.setPreSkin(true);
  r.render(cam, 0.016, { force: true });
  assert.deepEqual(log.errors, [], `SsssPass msaa:4 (ordinary + skinned + preSkin) errors: ${log.errors.join('; ')}`);
  r.dispose();
});
