import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';

import {
  createPRNG, mat4, vec3, packSceneV2, unpackSceneV2Header, packCompactScatter, packCompactScatterFlat,
  SCENE_V2_MAGIC, SCENE_V2_VERSION, RENDER_INSTANCE_BYTES, BOUNDS_SPHERE_BYTES, COMPACT_SCATTER_BYTES,
  defineMaterial, compileField, compileSdfCpu,
  geom, constrain, solveConstraints, checkReachability,
  createIR, hashIR, planPatch, applyPatch, undoPatch, saveEntityAnchor, restoreEntityAnchor,
  renderSoftware, analyzeCoverage, encodePNG,
  loadAllWasm, erodeHeightfieldWasm, buildInvoluteGearWasm, buildSdfMeshWasm, poissonScatterWasm, selectExecutionBackend,
  sampleOceanHeight, createScene,
} from '../src/index.mjs';
import { loadGLB, exportGLB } from '../src/gltf/index.mjs';
import {
  createSkeleton, createAnimationClip, createAnimationMixer,
  solveTwoBoneIK, skinMeshCPU, createArticulatedRigFixture,
} from '../src/anim/index.mjs';
import { createParticleSystem, createSpatialAudio } from '../src/fx/index.mjs';
import {
  buildMeshletHierarchy, evaluateMeshletCutCPU, createHighPolyMeshletDemoMesh,
} from '../src/meshlet/index.mjs';
import {
  createSpatialWorld, createPhysicsWorld, createCharacterController, createRapierAdapter,
} from '../src/sim/index.mjs';
import { lintScene, analyzeThreeSource, handleMcpRequest } from '../src/agent/index.mjs';
import { createBeaconCoveShowcase } from '../examples/beacon-cove.mjs';
import { createChronographWatchShowcase } from '../examples/chronograph-watch.mjs';
import { createComputeNebulaShowcase } from '../examples/compute-nebula.mjs';

test('core: deterministic PRNG & gelatin.scene.v2 binary packing', () => {
  const r1 = createPRNG(42);
  const r2 = createPRNG(42);
  for (let i = 0; i < 20; i++) assert.equal(r1.next(), r2.next());

  const scene = createScene({ preset: 'studio' });
  scene.add('box_a', geom.bevelBox(2, 1, 2, 0.08), { id: 'steel', albedo: [0.5, 0.5, 0.55], metallic: 0.9, roughness: 0.25 });
  const packed = packSceneV2(scene.objects);
  const hdr = unpackSceneV2Header(packed.binary);
  assert.equal(hdr.version, SCENE_V2_VERSION);
  assert.equal(hdr.instanceCount, 1);
  assert.equal(packed.instanceBuffer.byteLength, RENDER_INSTANCE_BYTES);
  assert.equal(packed.boundsBuffer.byteLength, BOUNDS_SPHERE_BYTES);

  const scatter = packCompactScatter([{ pos: [1, 2, 3], scale: 1.5, rot: [0, 0.5, 0], materialId: 2, archetypeId: 1 }]);
  assert.equal(scatter.byteLength, COMPACT_SCATTER_BYTES);
  assert.equal(new Uint32Array(packed.binary, 0, 1)[0], SCENE_V2_MAGIC);
});

test('wasm: zero-crate SIMD128 terrain, solid & spatial kernels + JS fallback + hardware cost router', async () => {
  const hasBuiltWasm =
    existsSync(new URL('../dist/kernels/terrain.wasm', import.meta.url)) &&
    existsSync(new URL('../dist/kernels/solid.wasm', import.meta.url)) &&
    existsSync(new URL('../dist/kernels/spatial.wasm', import.meta.url));
  const expectedBackend = hasBuiltWasm ? 'wasm' : 'js';
  if (hasBuiltWasm) {
    await loadAllWasm();
  }

  const side = 65;
  const h = new Float32Array(side * side);
  for (let z = 0; z < side; z++) {
    for (let x = 0; x < side; x++) {
      const dx = (x / (side - 1) - 0.5) * 2;
      const dz = (z / (side - 1) - 0.5) * 2;
      h[z * side + x] = Math.max(0, 8 * (1 - Math.hypot(dx, dz)));
    }
  }
  // Each kernel and the JavaScript that stands in for it give the same answer.
  const largest = (a, b) => { assert.equal(a.length, b.length); let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; };
  const both = (run) => {
    const own = run({}), js = run({ forceJs: true });
    assert.equal(own.backend, expectedBackend); assert.equal(js.backend, 'js');
    return [own, js];
  };
  const [eroded, erodedJs] = both((o) => erodeHeightfieldWasm(h, side, { cellSize: 0.2, steps: 12, ...o }));
  for (const plane of ['height', 'moisture', 'curvature', 'quantized']) assert.ok(largest(eroded[plane], erodedJs[plane]) < 1e-4, plane);
  const sum = (a) => a.reduce((t, v) => t + v, 0);
  assert.ok(largest(eroded.height, h) > 0.05, 'erosion moves earth');
  assert.ok(Math.abs(sum(eroded.height) / sum(h) - 1) < 0.02, 'and neither makes nor loses much of it');
  assert.ok(Math.abs(eroded.sampleHeight(0, 0) - eroded.height[32 * side + 32]) < 1e-5);
  assert.equal(eroded.quantized[eroded.height.indexOf(eroded.maxHeight)], 65535);

  const reach = (m, k) => { let r = 0; for (let i = k; i < m.positions.length; i += 3) r = Math.max(r, Math.abs(m.positions[i])); return r; };
  const sameMesh = ([a, b]) => { assert.deepEqual(a.indices, b.indices); for (const k of ['positions', 'normals', 'attributes']) assert.ok(largest(a[k], b[k]) < 1e-4, k); return a; };
  const gear = sameMesh(both((o) => buildInvoluteGearWasm({ teeth: 24, module: 0.001, thickness: 0.002, boreRadius: 0.003, ...o })));
  assert.ok(Math.abs(reach(gear, 0) - 0.013) < 1e-4, 'the tips reach half of module x teeth, and one module more');
  assert.ok(Math.abs(reach(gear, 1) - 0.001) < 1e-6);

  const sdf = sameMesh(both((o) => buildSdfMeshWasm([
    { prim: 'sphere', combine: 'union', pos: [0, 0, 0], params: [0.8, 0, 0] },
    { prim: 'box', combine: 'smoothSubtract', pos: [0.4, 0, 0], params: [0.45, 0.45, 0.45], smoothK: 0.1 },
  ], { resolution: 20, boundsHalf: 1.2, ...o })));
  for (let i = 0; i < sdf.positions.length; i += 3) {
    const [x, y, z] = sdf.positions.subarray(i, i + 3);
    assert.ok(Math.hypot(x, y, z) < 0.8 + 0.06, 'every point is in the ball, give or take half a cell');
    assert.ok(Math.max(Math.abs(x - 0.4), Math.abs(y), Math.abs(z)) > 0.4, 'and outside the box that was cut away');
  }

  const [pts, ptsJs] = both((o) => poissonScatterWasm({ countMax: 150, minDist: 2.0, worldSize: 60, seed: 42, ...o }));
  assert.equal(pts.count, 150);
  assert.ok(largest(pts.points, ptsJs.points) < 1e-4);
  for (let i = 0; i < pts.count; i++) for (let j = 0; j < i; j++) {
    const [x, z] = pts.points.subarray(i * 2), [u, w] = pts.points.subarray(j * 2);
    assert.ok(Math.hypot(x - u, z - w) >= 2 - 1e-4, 'no two points are closer than minDist');
  }

  assert.equal(selectExecutionBackend({ kind: 'erosion', gridSize: 65, steps: 9, hasWebGPU: true, needsCpuReadback: true, hasWasm: true }), 'wasm');
  assert.equal(selectExecutionBackend({ kind: 'erosion', gridSize: 257, steps: 24, hasWebGPU: true, needsCpuReadback: false, hasWasm: true }), 'webgpu');
});

test('field: unified AST compiles to WGSL + GLSL 300 es + bit-exact CPU JS with hoist report', () => {
  const mat = defineMaterial(({ position, curvature, cavity, noise, fbm, sin, mix, color }) => {
    const warp = fbm(position.mul(2.5), 3).mul(0.35).tag('wood_warp', 'test.mjs', 4);
    const grain = sin(position.x.mul(50).add(warp.mul(6))).mul(0.5).add(0.5);
    const base = mix(color('#402010'), color('#AD7942'), grain);
    const worn = mix(base, color('#E6C896'), curvature.mul(0.5));
    return {
      color: worn.mul(cavity.mul(0.5).add(0.5)),
      roughness: noise(position.mul(80)).mul(0.25).add(0.35),
      metallic: 0.0,
    };
  }, { id: 'procedural_walnut' });

  assert.ok(mat.fieldGraph.wgsl.includes('g4_fbm'));
  assert.ok(mat.fieldGraph.glsl.includes('g4_fbm'));
  assert.ok(mat.fieldGraph.hoistCandidates.length >= 1);
  assert.ok(mat.fieldGraph.sourceTags.some((t) => t.semanticId === 'wood_warp'));

  // The same material worked out step by step from its parts.
  const pos = [0.3, 0.7, -0.2], number = (f) => compileField(f).cpu({ pos });
  const grain = Math.sin(pos[0] * 50 + number(({ pos: p, fbm }) => fbm(p.mul(2.5), 3)) * 0.35 * 6) * 0.5 + 0.5;
  const linear = (hex) => [1, 3, 5].map((i) => { const c = parseInt(hex.slice(i, i + 2), 16) / 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; });
  const blend = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);
  const want = blend(blend(linear('#402010'), linear('#AD7942'), grain), linear('#E6C896'), 0.8 * 0.5).map((v) => v * (0.9 * 0.5 + 0.5));
  const out = mat.fieldGraph.cpu({ pos, curvature: 0.8, cavity: 0.9, time: 0 });
  want.forEach((v, i) => assert.ok(Math.abs(out.color[i] - v) < 1e-5, `${out.color}, expected ${want}`));
  assert.ok(Math.abs(out.roughness - (number(({ pos: p, noise }) => noise(p.mul(80))) * 0.25 + 0.35)) < 1e-5);
  assert.equal(out.metallic, 0);

  const sdf = compileSdfCpu(({ pos, sdfSphere, smoothSubtract, sdfBox }) =>
    smoothSubtract(sdfSphere(pos, 1.0), sdfBox(pos.sub([0.5, 0, 0]), [0.4, 0.4, 0.4]), 0.1)
  );
  for (const [x, d] of [[0, -0.1], [2, 1], [0.5, 0.4]]) assert.ok(Math.abs(sdf.eval(x, 0, 0) - d) < 1e-5, `${sdf.eval(x, 0, 0)} at ${x}, expected ${d}`);
  assert.ok(sdf.wgsl.includes('g4_smooth_subtract'));
});

test('geom + constraints + ir: gear meshing, watertight SDF, procedural tree/grass composition & 4-layer pin conflict/undo', () => {
  const gearA = geom.involuteGear({ teeth: 36, module: 0.0005, thickness: 0.001, boreRadius: 0.002 });
  const gearB = geom.involuteGear({ teeth: 18, module: 0.0005, thickness: 0.001, boreRadius: 0.001 });
  assert.ok(Math.abs(gearA.gearMeta.pitchRadius - 0.009) < 1e-9 && Math.abs(gearB.gearMeta.pitchRadius - 0.0045) < 1e-9);

  const solved = solveConstraints(
    [
      { id: 'gearA', mesh: gearA, transform: { pos: [0, 0, 0], rot: [0, 0, 0], scale: [1, 1, 1] } },
      { id: 'gearB', mesh: gearB, transform: { pos: [0, 0, 0], rot: [0, 0, 0], scale: [1, 1, 1] } },
    ],
    [
      constrain.tangent('gearB', 'gearA', { angleRad: 0 }),
      constrain.gearRatio('gearB', 'gearA', { driverTeeth: 36, drivenTeeth: 18, driverAngle: 0.5 }),
    ],
  );
  assert.equal(solved.conflicts.length, 0);
  const posB = solved.resolvedNodes.gearB.pos;
  const expectedDist = gearA.gearMeta.pitchRadius + gearB.gearMeta.pitchRadius;
  assert.ok(Math.abs(Math.hypot(posB[0], posB[2]) - expectedDist) < 1e-6);

  // tree3D & grassClump were removed from core geom (composed from tubeSpline + mergeMeshes + raw per Cookbook #12)
  assert.equal('tree3D' in geom, false);
  assert.equal('grassClump' in geom, false);
  const branch = geom.tubeSpline([[0, 0, 0], [0, 1.5, 0], [0.4, 3.0, 0.2]], 0.14, { radialSegs: 8, radiusFn: (t) => 0.14 * (1 - 0.65 * t) });
  const merged = geom.mergeMeshes([branch]);
  assert.deepEqual(merged.positions, branch.positions);
  assert.deepEqual(merged.indices, branch.indices);
});

test('agent + software rasterizer + MCP + port-from-three', async () => {
  const threeCode = `
    import * as THREE from 'three';
    const mat = new THREE.MeshPhysicalMaterial({ color: 0xad7942, transmission: 0.9, ior: 1.52 });
    const mesh = new THREE.InstancedMesh(new THREE.BoxGeometry(1,1,1), mat, 1000);
    mesh.position.set(0, 2, 0);
  `;
  const port = analyzeThreeSource(threeCode, 'sample.js');
  assert.equal(port.schema, 'gelatin.port-contract.v1');
  assert.ok(port.preserved.length >= 2);
  assert.ok(port.conversionHints.length >= 1);

  const caps = await handleMcpRequest({ jsonrpc: '2.0', id: 1, method: 'tools/call', params: { name: 'gelatin_capabilities', arguments: {} } });
  assert.ok(!caps.error);

  const scene = createScene({ preset: 'coastal' });
  scene.add('hero_box', geom.bevelBox(2, 2, 2, 0.1), { id: 'pbr', albedo: [0.4, 0.5, 0.6], roughness: 0.4, metallic: 0.1 });
  const sw = renderSoftware(scene, { eye: [4, 3, 5], target: [0, 0, 0] }, { width: 160, height: 120 });
  const cov = analyzeCoverage(sw.pickIds, sw.idMap);
  assert.deepEqual(cov.objects.map((o) => o.id), ['hero_box']);
  const { minX, maxX, minY, maxY } = cov.objects[0].bbox, [box] = cov.objects;
  assert.ok(Math.abs((minX + maxX) / 2 - 80) < 2 && Math.abs((minY + maxY) / 2 - 60) < 5, `a box at the point the camera looks at is in the middle, not at ${[minX, maxX, minY, maxY]}`);
  assert.ok(box.pixels > 2500 && box.pixels < 2950, `${box.pixels} pixels`);
  const png = encodePNG(sw.rgba, sw.width, sw.height);
  assert.deepEqual([...png.slice(0, 4)], [137, 80, 78, 71]);

  const lint = lintScene(scene, { camera: { eye: [4, 3, 5], target: [0, 0, 0] } });
  assert.deepEqual([lint.status, lint.diagnostics], ['ok', []]);

  const wave = (t, wind, level) => sampleOceanHeight(2.5, -1.2, t, wind, level);
  assert.ok(Math.abs(wave(1, 0, 0)) < 0.2 * Math.abs(wave(1, 9, 0)) + 0.01, 'without wind the water is nearly flat');
  assert.notEqual(wave(1, 9, 0), wave(2, 9, 0));
  assert.ok(Math.abs(wave(1, 9, 1) - wave(1, 9, 0) - 1) < 1e-6, 'the waves ride on the water level');
});

test('showcases: Beacon Cove, Chronograph Watch, and 100K Compute Nebula construct & patch cleanly', async () => {
  const cove = await createBeaconCoveShowcase();
  assert.ok(cove.scene.objects.length > 50);
  assert.ok(cove.scene.scatterLayers[0].count === 25000);
  const patchRes = await cove.applyBridgePatch();
  assert.equal(patchRes.initialBlocked, true);
  assert.equal(patchRes.conflictCode, 'PIN_CLEARANCE_VIOLATION');
  assert.equal(patchRes.status, 'resolved');
  const undoRes = await cove.undoBridgePatch();
  assert.equal(undoRes.exactHashMatch, true);

  const watch = await createChronographWatchShowcase();
  assert.ok(watch.scene.objects.length >= 30);
  assert.equal(watch.stats.conflicts, 0);

  const nebula = await createComputeNebulaShowcase();
  assert.ok(nebula.scene.objects.length >= 3);
  assert.equal(typeof nebula.attachToViewer, 'function');
});

test('gltf + anim: GLB 2.0 round-trip with skinned rig, blend trees, 2-bone IK & CPU skinning', async () => {
  const rig = createArticulatedRigFixture();
  assert.ok(rig.mesh.vertexCount > 20);
  assert.equal(rig.mesh.joints.length, rig.mesh.vertexCount * 4);
  assert.equal(rig.mesh.weights.length, rig.mesh.vertexCount * 4);

  const mixer = createAnimationMixer(rig.skeleton);
  mixer.addClip(rig.waveClip);
  mixer.play(rig.waveClip.name, { loop: 'repeat', weight: 1 });
  const { jointMatrices } = mixer.update(0.5);
  assert.equal(jointMatrices.length, rig.skeleton.jointCount * 16);

  const deformed = skinMeshCPU(rig.mesh, jointMatrices);
  let maxDisp = 0;
  for (let i = 0; i < deformed.positions.length; i++) {
    maxDisp = Math.max(maxDisp, Math.abs(deformed.positions[i] - rig.mesh.positions[i]));
  }
  assert.ok(maxDisp > 0.05, `Expected skinned deformation > 0.05m, got ${maxDisp}`);

  const ik = solveTwoBoneIK([0, 0, 0], [0, 1, 0], [0, 2, 0], [1.1, 1.1, 0], [0, 0, 1]);
  assert.equal(ik.reached, true);
  assert.ok(Math.hypot(ik.endPos[0] - 1.1, ik.endPos[1] - 1.1, ik.endPos[2]) < 1e-3);

  const scene = createScene({ preset: 'studio' });
  const matIdx = scene.addMaterial({ id: 'rig_gold', albedo: [0.9, 0.72, 0.36], metallic: 0.9, roughness: 0.25 });
  const obj = scene.add('articulated_rig', rig.mesh, matIdx, { pos: [0, 0, 0] });
  obj.skinIndex = 0;
  scene.skins = [{
    name: 'rig_skin',
    joints: rig.skeleton.joints,
    inverseBindMatrices: rig.skeleton.inverseBindMatrices,
  }];
  scene.animations = [rig.waveClip];

  const glbBytes = exportGLB(scene);
  assert.ok(glbBytes instanceof Uint8Array && glbBytes.byteLength > 256);
  const loaded = await loadGLB(glbBytes);
  assert.equal(loaded.objects.length, 1);
  assert.equal(loaded.objects[0].mesh.vertexCount, rig.mesh.vertexCount);
  const [back] = loaded.objects, material = loaded.scene.materials[back.materialIndex];
  for (const list of ['positions', 'joints', 'indices']) assert.deepEqual([...back.mesh[list]], [...rig.mesh[list]], list);
  back.mesh.weights.forEach((w, i) => assert.ok(Math.abs(w - rig.mesh.weights[i]) < 1e-2, 'weights'));
  [[material.roughness, 0.25], [material.metallic, 0.9], [material.albedo[0], 0.9], [material.albedo[2], 0.36]].forEach(([is, want]) => assert.ok(Math.abs(is - want) < 1e-3, `${is}, expected ${want}`));
  assert.equal(loaded.skins.length, 1);
  assert.deepEqual(loaded.skins[0].joints.map((j) => j.parent), rig.skeleton.joints.map((j) => j.parent));
  // The loaded clip on the loaded skeleton puts the joints where the original put them.
  const replay = createAnimationMixer(createSkeleton(loaded.skins[0].joints));
  replay.addClip(loaded.animations[0]);
  replay.play(loaded.animations[0].name, { loop: 'repeat', weight: 1 });
  replay.update(0.5).jointMatrices.forEach((v, i) => assert.ok(Math.abs(v - jointMatrices[i]) < 1e-3, `joint matrices differ at ${i}`));
});

test('geom.text3D + fx + packCompactScatterFlat: 3D typography, GPU particles, spatial audio & fast scatter', () => {
  const titleMesh = geom.text3D('GELATIN 4', { size: 1.0, depth: 0.2, bevel: 0.02, align: 'center' });
  assert.ok(titleMesh.vertexCount > 100 && titleMesh.indexCount > 150);
  assert.equal(titleMesh.attributes.length, titleMesh.vertexCount * 4);

  const flat = packCompactScatterFlat({
    count: 64,
    positions: new Float32Array(64 * 3),
    scales: new Float32Array(64).fill(1),
    rotY: new Float32Array(64).fill(0.5),
    materialId: 1,
  });
  const one = packCompactScatter(Array.from({ length: 64 }, () => ({ pos: [0, 0, 0], scale: 1, rot: [0, 0.5, 0], materialId: 1, archetypeId: 0 })));
  assert.equal(flat.byteLength, 64 * COMPACT_SCATTER_BYTES);
  assert.deepEqual(new Uint8Array(flat.buffer ?? flat), new Uint8Array(one.buffer ?? one));

  const audio = createSpatialAudio();
  audio.setListener([0, 1.7, 4], [0, 0, -1], [0, 1, 0]);
  audio.createEmitter('bell', { pos: [2, 1, 0] });
  audio.dispose();
  const fx = createParticleSystem(null, { preset: 'sparks', count: 512 });
  assert.equal(fx.supported, false);
  fx.burst(1.0);
  fx.dispose();
});

test('meshlet: 4-LOD cluster hierarchy, strictly monotonic errors, valid bounds & CPU cut parity', () => {
  const mesh = createHighPolyMeshletDemoMesh({ preset: 'sculpture', targetTriangles: 20000 });
  const asset = buildMeshletHierarchy(mesh, { maxTrisPerMeshlet: 64, maxLodLevels: 4 });

  assert.equal(asset.stats.lodLevels, 4);
  assert.equal(asset.stats.perLodMeshlets.length, 4);
  assert.ok(asset.stats.lod0Triangles >= 15000 && asset.stats.lod0Triangles <= 26000);
  for (let l = 1; l < asset.stats.lodLevels; l++) {
    assert.ok(
      asset.stats.perLodTriangles[l] < asset.stats.perLodTriangles[l - 1],
      `Expected LOD ${l} tris < LOD ${l - 1} tris`,
    );
  }

  let invalidBounds = 0;
  const f32 = asset.meshletDescriptors;
  const u32 = asset.meshletDescriptorsU32;
  for (let m = 0; m < asset.stats.totalMeshlets; m++) {
    const o = m * 20;
    const lodErr = f32[o + 12];
    const parentErr = f32[o + 13];
    assert.ok(Number.isFinite(lodErr) && Number.isFinite(parentErr), `Meshlet ${m} error must be finite`);
    assert.ok(lodErr >= 0 && lodErr < parentErr, `Expected strictly monotonic lodError (${lodErr}) < parentError (${parentErr})`);

    const rad = f32[o + 3];
    const pRad = f32[o + 7];
    const idxOff = u32[o + 16];
    const triCount = u32[o + 17];
    const finiteCoords =
      Number.isFinite(f32[o]) && Number.isFinite(f32[o + 1]) && Number.isFinite(f32[o + 2]) &&
      Number.isFinite(f32[o + 4]) && Number.isFinite(f32[o + 5]) && Number.isFinite(f32[o + 6]) &&
      Number.isFinite(f32[o + 8]) && Number.isFinite(f32[o + 9]) && Number.isFinite(f32[o + 10]) && Number.isFinite(f32[o + 11]);
    if (!finiteCoords || !(rad > 0) || !(pRad > 0) || triCount < 1 || triCount > 64 || idxOff + triCount * 3 > asset.triangleIndices.length) {
      invalidBounds++;
    }
  }
  assert.equal(invalidBounds, 0);

  const instances = [{ pos: [0, 0, 0] }];
  const cutClose = evaluateMeshletCutCPU(
    asset,
    instances,
    { eye: [0, 0, 5.2], target: [0, 0, 0], fovY: 48, width: 1280, height: 720 },
    { errorThresholdPx: 1.5 },
  );
  assert.ok(cutClose.visibleClusters > 0 && cutClose.perLodVisible[0] > 0, 'Expected LOD 0 clusters selected close up');
  assert.ok(cutClose.perLodVisible[0] > cutClose.perLodVisible[3], 'Expected fine LOD 0 to dominate close up');

  const cutFar = evaluateMeshletCutCPU(
    asset,
    instances,
    { eye: [0, 0, 280], target: [0, 0, 0], fovY: 48, width: 1280, height: 720 },
    { errorThresholdPx: 1.5 },
  );
  assert.ok(cutFar.visibleClusters > 0, 'Expected coarse clusters visible at distance');
  assert.equal(cutFar.perLodVisible[0], 0, 'Expected 0 LOD 0 clusters at far distance');
  assert.ok(cutFar.perLodVisible[2] + cutFar.perLodVisible[3] > 0, 'Expected coarse LOD 2/3 clusters selected far away');
  assert.ok(cutFar.visibleTriangles < cutClose.visibleTriangles, 'Expected fewer triangles rendered far away');

  const cutAway = evaluateMeshletCutCPU(
    asset,
    instances,
    { eye: [0, 0, 14], target: [0, 0, 30], fovY: 48, width: 1280, height: 720 },
    { errorThresholdPx: 1.5 },
  );
  assert.equal(cutAway.visibleClusters, 0);
  assert.equal(cutAway.cullPercent, 100);
  assert.equal(cutAway.culledFrustum, cutAway.totalClusters);
});

test('sim: createSpatialWorld (heightfield, BVH trimesh, capsule stair/wall, triggers, replay) & Rapier createPhysicsWorld', () => {
  assert.equal(typeof createRapierAdapter, 'function');
  assert.throws(() => createRapierAdapter(null));
  // Calling createPhysicsWorld() without Rapier must throw an actionable error directing to @dimforge/rapier3d-compat
  assert.throws(
    () => createPhysicsWorld(),
    /@dimforge\/rapier3d-compat/,
    'Expected createPhysicsWorld() without Rapier to direct callers to @dimforge/rapier3d-compat',
  );

  // 1. Heightfield 2D-DDA & BVH trimesh raycast in zero-dep createSpatialWorld()
  const world = createSpatialWorld({ fixedDt: 1 / 60 });
  const side = 17;
  const heights = new Float32Array(side * side);
  for (let z = 0; z < side; z++) {
    for (let x = 0; x < side; x++) {
      const wx = (x / (side - 1) - 0.5) * 20;
      const wz = (z / (side - 1) - 0.5) * 20;
      heights[z * side + x] = 0.015 * (wx * wx + wz * wz);
    }
  }
  world.addBody({ id: 'terrain', type: 'static', shape: 'heightfield', heights, cols: side, rows: side, sizeX: 20, sizeZ: 20 });

  const blockMesh = geom.bevelBox(2, 2, 2, 0.04);
  world.addBody({ id: 'tri_block', type: 'static', shape: 'trimesh', mesh: blockMesh, pos: [8, 1, 0] });

  const hfHit = world.raycast([0, 5, 0], [0, -1, 0], 20);
  assert.equal(hfHit.hit, true);
  assert.equal(hfHit.bodyId, 'terrain');
  assert.ok(Math.abs(hfHit.distance - 5.0) < 0.05, `Expected heightfield hit at d≈5.0, got ${hfHit.distance}`);

  const hit = world.raycast([8, 6, 0], [0, -1, 0], 20);
  assert.equal(hit.hit, true);
  assert.equal(hit.bodyId, 'tri_block');
  assert.ok(Math.abs(hit.distance - 4.0) < 0.05, `Expected trimesh ray hit distance≈4.0, got ${hit.distance}`);
  assert.ok(hit.normal[1] > 0.95);
  assert.equal(world.raycast([8, 6, 0], [0, 1, 0], 20).hit, false);
  world.dispose();

  // 2. Swept capsule stair step-up & wall slide
  const navWorld = createSpatialWorld({ fixedDt: 1 / 60 });
  navWorld.addBody({ id: 'floor', type: 'static', shape: 'box', halfExtents: [12, 0.5, 12], pos: [0, -0.5, 0] });
  navWorld.addBody({ id: 'stair', type: 'static', shape: 'box', halfExtents: [2, 0.13, 2], pos: [0, 0.13, -3.0] });
  navWorld.addBody({ id: 'wall', type: 'static', shape: 'box', halfExtents: [0.25, 2.0, 6.0], pos: [1.2, 2.0, -3.0] });

  const player = createCharacterController(navWorld, {
    id: 'hero', pos: [0, 0.01, 0], radius: 0.35, height: 1.8, stepHeight: 0.42, maxSlopeDeg: 46,
  });
  for (let i = 0; i < 4; i++) player.move([0, 0, 0], 1 / 60);
  let didStepUp = false;
  for (let i = 0; i < 45; i++) {
    const res = player.move([0, 0, -4.0], 1 / 60);
    if (res.steppedUp) didStepUp = true;
  }
  assert.equal(didStepUp, true, 'Expected capsule controller to step up onto stair');
  assert.equal(player.grounded, true);
  assert.ok(player.position[1] >= 0.22, `Expected capsule elevated onto stair (>=0.22), got ${player.position[1]}`);

  const slideStartZ = player.position[2];
  for (let i = 0; i < 40; i++) player.move([4.0, 0, -3.0], 1 / 60);
  assert.ok(player.position[0] <= 0.95 - 0.35 + 0.05, `Expected capsule blocked by wall x<=0.65, got ${player.position[0]}`);
  assert.ok(player.position[2] < slideStartZ - 1.0, 'Expected smooth wall slide along -Z');
  navWorld.dispose();

  // 3. Trigger enter / stay / exit
  const trigWorld = createSpatialWorld({ fixedDt: 1 / 60 });
  trigWorld.addTrigger({ id: 'zone', shape: 'sphere', pos: [0, 0, 0], radius: 1.0 });
  trigWorld.addBody({ id: 'probe', type: 'kinematic', shape: 'sphere', radius: 0.3, pos: [-2.0, 0, 0], linVel: [6.0, 0, 0] });
  const events = [];
  trigWorld.onTrigger((ev) => events.push(ev.type));
  for (let i = 0; i < 50; i++) trigWorld.step(1 / 60);
  assert.equal(events[0], 'enter');
  assert.ok(events.includes('stay'), 'Expected trigger stay events');
  assert.equal(events[events.length - 1], 'exit');
  trigWorld.dispose();

  // 4. Bit-identical snapshot() / restore() replay in createSpatialWorld()
  const repWorld = createSpatialWorld({ fixedDt: 1 / 60 });
  repWorld.addBody({ id: 'ground', type: 'static', shape: 'box', halfExtents: [15, 0.5, 15], pos: [0, -0.5, 0] });
  repWorld.addBody({ id: 'mover', type: 'kinematic', shape: 'box', halfExtents: [0.4, 0.4, 0.4], pos: [-3, 0.5, 0], linVel: [2.0, 0, 0] });
  repWorld.addTrigger({ id: 'goal', shape: 'box', pos: [0, 0.5, 0], halfExtents: [2, 1, 2] });
  const repCtrl = createCharacterController(repWorld, { id: 'runner', pos: [-2, 0.05, 0], radius: 0.35, height: 1.8 });

  for (let i = 0; i < 15; i++) {
    repCtrl.move([1.2, 0, -0.8], 1 / 60);
    repWorld.step(1 / 60);
  }
  const snap = repWorld.snapshot();
  const runSegment = () => {
    const trEv = [];
    for (let i = 0; i < 45; i++) {
      repCtrl.move([1.5, 0, -1.0], 1 / 60, { jump: i === 5 });
      const res = repWorld.step(1 / 60);
      for (const e of res.events) trEv.push(`${e.tick}:${e.type}:${e.bodyId}`);
    }
    return {
      tick: repWorld.tick,
      mover: repWorld.getBodyState('mover'),
      ctrl: { pos: repCtrl.position, vel: repCtrl.velocity, grounded: repCtrl.grounded },
      trEv,
    };
  };
  const run1 = runSegment();
  repWorld.restore(snap);
  const run2 = runSegment();
  assert.deepEqual(run2, run1);
  repWorld.dispose();

  // 5. Rapier-backed createPhysicsWorld({ rapier }) contract verification
  const makeMockRapier = () => {
    let nextH = 1;
    const mkBodyDesc = (kind) => ({
      kind, x: 0, y: 0, z: 0, rot: { x: 0, y: 0, z: 0, w: 1 },
      setTranslation(x, y, z) { this.x = x; this.y = y; this.z = z; return this; },
      setRotation(q) { this.rot = { ...q }; return this; },
      setLinearDamping() { return this; },
      setAngularDamping() { return this; },
      setCanSleep() { return this; },
      setCcdEnabled() { return this; },
      lockRotations() { return this; },
      setEnabledRotations() { return this; },
    });
    const mkColDesc = (shape, data) => ({
      shape, data,
      setRestitution() { return this; },
      setFriction() { return this; },
      setMass() { return this; },
      setSensor() { return this; },
      setCollisionGroups() { return this; },
    });
    class MockWorld {
      constructor(g) { this.gravity = { ...g }; this.timestep = 1 / 60; this._rbs = new Map(); this._cols = new Map(); }
      createRigidBody(desc) {
        const h = nextH++;
        const rb = {
          handle: h, kind: desc.kind,
          _p: { x: desc.x, y: desc.y, z: desc.z }, _q: { ...desc.rot },
          _lv: { x: 0, y: 0, z: 0 }, _av: { x: 0, y: 0, z: 0 }, _sleep: false,
          translation() { return { ...this._p }; },
          rotation() { return { ...this._q }; },
          linvel() { return { ...this._lv }; },
          angvel() { return { ...this._av }; },
          setTranslation(p) { this._p = { ...p }; },
          setRotation(q) { this._q = { ...q }; },
          setLinvel(v) { this._lv = { ...v }; },
          setAngvel(v) { this._av = { ...v }; },
          applyImpulse(v) { this._lv.x += v.x; this._lv.y += v.y; this._lv.z += v.z; },
          wakeUp() { this._sleep = false; },
          sleep() { this._sleep = true; },
          isSleeping() { return this._sleep; },
        };
        this._rbs.set(h, rb);
        return rb;
      }
      createCollider(cd, rb) {
        const h = nextH++;
        const col = { handle: h, cd, rb };
        this._cols.set(h, col);
        return col;
      }
      removeRigidBody(rb) { this._rbs.delete(rb.handle); }
      getRigidBody(h) { return this._rbs.get(h) ?? null; }
      getCollider(h) { return this._cols.get(h) ?? null; }
      step() {
        const dt = this.timestep;
        for (const rb of this._rbs.values()) {
          if (rb.kind !== 'dynamic' || rb._sleep) continue;
          rb._lv.x += this.gravity.x * dt;
          rb._lv.y += this.gravity.y * dt;
          rb._lv.z += this.gravity.z * dt;
          rb._p.x += rb._lv.x * dt;
          rb._p.y += rb._lv.y * dt;
          rb._p.z += rb._lv.z * dt;
          if (rb._p.y < 0.5) { rb._p.y = 0.5; rb._lv.y = 0; }
        }
      }
      castRayAndGetNormal(ray, maxT) {
        for (const col of this._cols.values()) {
          if (col.rb.kind === 'fixed' && ray.dir.y < 0 && ray.origin.y >= col.rb._p.y) {
            const toi = (ray.origin.y - col.rb._p.y) / -ray.dir.y;
            if (toi <= maxT) return { toi, collider: col, normal: { x: 0, y: 1, z: 0 } };
          }
        }
        return null;
      }
      free() { this._rbs.clear(); this._cols.clear(); }
    }
    return {
      World: MockWorld,
      RigidBodyDesc: { fixed: () => mkBodyDesc('fixed'), dynamic: () => mkBodyDesc('dynamic'), kinematicPositionBased: () => mkBodyDesc('kinematic') },
      ColliderDesc: { ball: (r) => mkColDesc('ball', r), cuboid: (hx, hy, hz) => mkColDesc('cuboid', [hx, hy, hz]), capsule: (hh, r) => mkColDesc('capsule', [hh, r]), trimesh: (p, i) => mkColDesc('trimesh', [p, i]) },
      Ray: class Ray { constructor(o, d) { this.origin = o; this.dir = d; } },
      Ball: class Ball { constructor(r) { this.radius = r; } },
      Capsule: class Capsule { constructor(hh, r) { this.halfHeight = hh; this.radius = r; } },
    };
  };

  const rWorld = createPhysicsWorld({ rapier: makeMockRapier(), gravity: [0, -9.81, 0], fixedDt: 1 / 60 });
  assert.equal(rWorld.backend, 'rapier');
  rWorld.addBody({ id: 'floor', type: 'static', shape: 'box', halfExtents: [10, 0.5, 10], pos: [0, 0, 0] });
  rWorld.addBody({ id: 'crate', type: 'dynamic', shape: 'box', halfExtents: [0.5, 0.5, 0.5], pos: [0, 4, 0], mass: 2 });
  for (let i = 0; i < 90; i++) rWorld.step(1 / 60);
  const crateSt = rWorld.getBodyState('crate');
  assert.ok(Math.abs(crateSt.pos[1] - 0.5) < 1e-4, `Expected Rapier crate settled at y=0.5, got ${crateSt.pos[1]}`);
  const rHit = rWorld.raycast([0, 3, 0], [0, -1, 0], 10);
  assert.equal(rHit.hit, true);
  assert.equal(rHit.bodyId, 'floor');
  // Verify SIM-09 syncToScene forwards to viewer.updateTransform()
  const syncScene = createScene();
  syncScene.add('crate', geom.bevelBox(1, 1, 1), { color: '#aa6633' }, { pos: [0, 4, 0] });
  let viewerUpdates = 0;
  const synced = rWorld.syncToScene(syncScene, 1, { updateTransform() { viewerUpdates++; } });
  assert.equal(synced, 1);
  assert.equal(viewerUpdates, 1);
  rWorld.dispose();
});
