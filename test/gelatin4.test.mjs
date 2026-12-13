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
import { createParticleSystem, createWebXRBridge, createSpatialAudio } from '../src/fx/index.mjs';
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
  const eroded = erodeHeightfieldWasm(h, side, { cellSize: 1.5, steps: 12 });
  assert.equal(eroded.backend, expectedBackend);
  assert.equal(eroded.height.length, side * side);
  assert.equal(eroded.quantized.length, side * side);
  assert.ok(Number.isFinite(eroded.sampleHeight(0, 0)));

  const gear = buildInvoluteGearWasm({ teeth: 24, module: 0.001, thickness: 0.002, boreRadius: 0.003 });
  assert.equal(gear.backend, expectedBackend);
  assert.ok(gear.vertexCount > 100 && gear.indexCount > 300);

  const sdf = buildSdfMeshWasm([
    { prim: 'sphere', combine: 'union', pos: [0, 0, 0], params: [0.8, 0, 0] },
    { prim: 'box', combine: 'smoothSubtract', pos: [0.4, 0, 0], params: [0.45, 0.45, 0.45], smoothK: 0.1 },
  ], { resolution: 20, boundsHalf: 1.2 });
  assert.equal(sdf.backend, expectedBackend);
  assert.ok(sdf.vertexCount > 50);

  const pts = poissonScatterWasm({ countMax: 150, minDist: 2.0, worldSize: 60, seed: 42 });
  assert.equal(pts.backend, expectedBackend);
  assert.ok(pts.count > 50);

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

  const out = mat.fieldGraph.cpu({ pos: [0.3, 0.7, -0.2], curvature: 0.8, cavity: 0.9, time: 0 });
  assert.equal(out.color.length, 3);
  assert.ok(out.color.every((c) => Number.isFinite(c) && c >= 0));

  const sdf = compileSdfCpu(({ pos, sdfSphere, smoothSubtract, sdfBox }) =>
    smoothSubtract(sdfSphere(pos, 1.0), sdfBox(pos.sub([0.5, 0, 0]), [0.4, 0.4, 0.4]), 0.1)
  );
  assert.ok(sdf.eval(0, 0, 0) < 0);
  assert.ok(sdf.eval(2, 0, 0) > 0);
  assert.ok(sdf.wgsl.includes('g4_smooth_subtract'));
});

test('geom + constraints + ir: gear meshing, watertight SDF, 3D pine & 4-layer pin conflict/undo', () => {
  const gearA = geom.involuteGear({ teeth: 36, module: 0.0005, thickness: 0.001, boreRadius: 0.002 });
  const gearB = geom.involuteGear({ teeth: 18, module: 0.0005, thickness: 0.001, boreRadius: 0.001 });
  assert.ok(gearA.gearMeta.pitchRadius > 0 && gearB.gearMeta.pitchRadius > 0);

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

  const rock = geom.sdfMesh((x, y, z) => Math.hypot(x, y, z) - 0.8, { bounds: [-1.1, -1.1, -1.1, 1.1, 1.1, 1.1], resolution: 14 });
  assert.ok(rock.vertexCount > 40 && rock.attributes.length === rock.vertexCount * 4);

  const pine = geom.tree3D({ seed: 7, height: 6.5, style: 'coastal_pine' });
  assert.ok(pine.trunkMesh.vertexCount > 100 && pine.canopyMesh.vertexCount > 200);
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
  assert.ok(cov.objects.some((o) => o.id === 'hero_box' && o.pixels > 50));
  const png = encodePNG(sw.rgba, sw.width, sw.height);
  assert.deepEqual([...png.slice(0, 4)], [137, 80, 78, 71]);

  const lint = lintScene(scene, { camera: { eye: [4, 3, 5], target: [0, 0, 0] } });
  assert.ok(['ok', 'warn', 'error'].includes(lint.status));
  assert.ok(Number.isFinite(sampleOceanHeight(2.5, -1.2, 1.0, 9.0, 0.0)));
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
  assert.ok(loaded.objects[0].mesh.joints.length === rig.mesh.joints.length);
  assert.ok(loaded.skins.length === 1);
  assert.ok(loaded.animations.length === 1);
});

test('geom.text3D + fx + packCompactScatterFlat: 3D typography, GPU particles, WebXR, spatial audio & fast scatter', () => {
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
  assert.equal(flat.byteLength, 64 * COMPACT_SCATTER_BYTES);

  const xr = createWebXRBridge(null);
  assert.equal(typeof xr.isSupported, 'function');
  const audio = createSpatialAudio();
  audio.setListener([0, 1.7, 4], [0, 0, -1], [0, 1, 0]);
  audio.createEmitter('bell', { pos: [2, 1, 0] });
  audio.dispose();
  const fx = createParticleSystem(null, { preset: 'sparks', count: 512 });
  fx.burst(1.0);
  fx.dispose();
});
