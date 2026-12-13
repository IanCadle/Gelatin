// Value-asserting anti-mutation hardening suite (PKG-2, DOC-5, PKG-3, GLTF-6/DOC-2, DOC-1)
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import * as THREE from 'three';
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js';
import { GLTFExporter } from 'three/examples/jsm/exporters/GLTFExporter.js';

import {
  mat4, eulerToQuat, createScene, geom,
  defineMaterial, compileField,
  constrain, solveConstraints,
  OrbitCameraController, renderSoftware, analyzeCoverage,
} from '../src/index.mjs';
import { ENVIRONMENT_PRESETS, normalizeEnvironment } from '../src/viewer/index.mjs';
import {
  parseGLTF, loadGLB, exportGLB,
  encodeMeshoptVertexBuffer, decodeMeshoptVertexBuffer,
  decodeMeshoptIndexBuffer, applyMeshoptFilter,
} from '../src/gltf/index.mjs';
import {
  createSkeleton, createAnimationClip, createAnimationMixer,
  sampleTrack, createArticulatedRigFixture, applyTwoBoneIK,
} from '../src/anim/index.mjs';
import { lintScene, analyzeThreeSource } from '../src/agent/index.mjs';
import { buildMeshletHierarchy, attachMeshletRuntime } from '../src/meshlet/index.mjs';
import { createSpatialWorld } from '../src/sim/index.mjs';
import { createParticleSystem } from '../src/fx/index.mjs';

const EPS = 1e-5;
const approx = (a, b, tol = EPS, msg = '') => {
  assert.ok(Math.abs(a - b) <= tol, `${msg} expected ${a} ≈ ${b} (diff=${Math.abs(a - b)}, tol=${tol})`);
};

function signedVolume(mesh) {
  const p = mesh.positions;
  const idx = mesh.indices;
  let vol6 = 0;
  for (let i = 0; i < idx.length; i += 3) {
    const a = idx[i] * 3, b = idx[i + 1] * 3, c = idx[i + 2] * 3;
    const ax = p[a], ay = p[a + 1], az = p[a + 2];
    const bx = p[b], by = p[b + 1], bz = p[b + 2];
    const cx = p[c], cy = p[c + 1], cz = p[c + 2];
    vol6 += ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx);
  }
  return vol6 / 6;
}

// 1. Rotation matrix exact signed trig values (catches flipped sin/cos signs in mat4.fromTRS & eulerToQuat)
test('hardening[1]: rotation matrix exact signed trig values across X/Y/Z and YXZ Euler', () => {
  const a = 0.73;
  const c = Math.cos(a), s = Math.sin(a);

  // +X rotation: (0, 1, 0) -> (0, cos a, +sin a); (0, 0, 1) -> (0, -sin a, cos a)
  const mx = mat4.fromTRS([0, 0, 0], [a, 0, 0], [1, 1, 1]);
  const vxY = mat4.transformPoint(mx, [0, 1, 0]);
  const vxZ = mat4.transformPoint(mx, [0, 0, 1]);
  approx(vxY[0], 0, EPS, 'Rx*Y.x');
  approx(vxY[1], c, EPS, 'Rx*Y.y');
  approx(vxY[2], s, EPS, 'Rx*Y.z');
  approx(vxZ[1], -s, EPS, 'Rx*Z.y');
  approx(vxZ[2], c, EPS, 'Rx*Z.z');

  // +Y rotation: (0, 0, 1) -> (+sin a, 0, cos a); (1, 0, 0) -> (cos a, 0, -sin a)
  const my = mat4.fromTRS([0, 0, 0], [0, a, 0], [1, 1, 1]);
  const vyZ = mat4.transformPoint(my, [0, 0, 1]);
  const vyX = mat4.transformPoint(my, [1, 0, 0]);
  approx(vyZ[0], s, EPS, 'Ry*Z.x');
  approx(vyZ[2], c, EPS, 'Ry*Z.z');
  approx(vyX[0], c, EPS, 'Ry*X.x');
  approx(vyX[2], -s, EPS, 'Ry*X.z');
  // Column-major exact entries
  approx(my[0], c, EPS, 'my[0]');
  approx(my[2], -s, EPS, 'my[2]');
  approx(my[8], s, EPS, 'my[8]');
  approx(my[10], c, EPS, 'my[10]');

  // +Z rotation: (1, 0, 0) -> (cos a, +sin a, 0); (0, 1, 0) -> (-sin a, cos a, 0)
  const mz = mat4.fromTRS([0, 0, 0], [0, 0, a], [1, 1, 1]);
  const vzX = mat4.transformPoint(mz, [1, 0, 0]);
  const vzY = mat4.transformPoint(mz, [0, 1, 0]);
  approx(vzX[0], c, EPS, 'Rz*X.x');
  approx(vzX[1], s, EPS, 'Rz*X.y');
  approx(vzY[0], -s, EPS, 'Rz*Y.x');
  approx(vzY[1], c, EPS, 'Rz*Y.y');

  // Combined YXZ Euler must match quaternion form AND Three.js YXZ Matrix4 bit-for-bit within 1e-5
  const rx = 0.41, ry = -0.87, rz = 0.29;
  const mEuler = mat4.fromTRS([1, -2, 3], [rx, ry, rz], [2, 3, 4]);
  const mQuat = mat4.fromTRS([1, -2, 3], null, [2, 3, 4], eulerToQuat(rx, ry, rz));
  const tMat = new THREE.Matrix4().compose(
    new THREE.Vector3(1, -2, 3),
    new THREE.Quaternion().setFromEuler(new THREE.Euler(rx, ry, rz, 'YXZ')),
    new THREE.Vector3(2, 3, 4),
  );
  for (let i = 0; i < 16; i++) {
    approx(mEuler[i], mQuat[i], 1e-5, `mEuler[${i}] vs mQuat`);
    approx(mEuler[i], tMat.elements[i], 1e-5, `mEuler[${i}] vs THREE`);
  }
});

// 2. WGSL smoothstep(a, b, x) & GLSL mix(a, b, t) exact argument order
test('hardening[2]: WGSL smoothstep(a, b, x) & GLSL mix(a, b, t) exact argument order and values', () => {
  const sm = compileField(({ pos, smoothstep }) => smoothstep(0.2, 0.8, pos.x));
  assert.match(sm.wgsl, /g4_smoothstep_f32\(\s*0\.2\s*,\s*0\.8\s*,\s*inp\.pos\.x\s*\)/);
  approx(sm.cpu({ pos: [0.2, 0, 0] }), 0.0, 1e-6, 'smoothstep(0.2,0.8,0.2)');
  approx(sm.cpu({ pos: [0.35, 0, 0] }), 0.15625, 1e-6, 'smoothstep(0.2,0.8,0.35)');
  approx(sm.cpu({ pos: [0.5, 0, 0] }), 0.5, 1e-6, 'smoothstep(0.2,0.8,0.5)');
  approx(sm.cpu({ pos: [0.8, 0, 0] }), 1.0, 1e-6, 'smoothstep(0.2,0.8,0.8)');

  // Reversed edges smoothstep(0.8, 0.2, x) must invert smoothly
  const smRev = compileField(({ pos, smoothstep }) => smoothstep(0.8, 0.2, pos.x));
  assert.match(smRev.wgsl, /g4_smoothstep_f32\(\s*0\.8\s*,\s*0\.2\s*,\s*inp\.pos\.x\s*\)/);
  approx(smRev.cpu({ pos: [0.35, 0, 0] }), 1 - 0.15625, 1e-6, 'smoothstep(0.8,0.2,0.35)');

  // GLSL mix(a, b, t) exact argument order and value
  const mx = compileField(({ pos, mix }) => mix(10.0, 20.0, pos.x));
  assert.match(mx.glsl, /mix\(\s*10\.0\s*,\s*20\.0\s*,\s*inp\.pos\.x\s*\)/);
  assert.match(mx.wgsl, /mix\(\s*10\.0\s*,\s*20\.0\s*,\s*inp\.pos\.x\s*\)/);
  approx(mx.cpu({ pos: [0.0, 0, 0] }), 10.0, 1e-6, 'mix(10,20,0)');
  approx(mx.cpu({ pos: [0.25, 0, 0] }), 12.5, 1e-6, 'mix(10,20,0.25)');
  approx(mx.cpu({ pos: [1.0, 0, 0] }), 20.0, 1e-6, 'mix(10,20,1)');
});

// 3. Sphere outward winding & positive signed volume (catches inverted triangle winding)
test('hardening[3]: sphere & closed primitives have positive outward signed volume and outward face normals', () => {
  const r = 1.5;
  const sph = geom.sphere(r, 32, 24);
  const expectedVol = (4 / 3) * Math.PI * r * r * r;
  const vol = signedVolume(sph);
  assert.ok(vol > 0, `Expected positive signed volume for outward-wound sphere, got ${vol}`);
  assert.ok(Math.abs(vol - expectedVol) / expectedVol < 0.02, `Sphere volume ${vol} deviates from ${expectedVol}`);

  // Every non-degenerate triangle cross product must point outward from origin
  const p = sph.positions, idx = sph.indices;
  let outward = 0, inward = 0;
  for (let i = 0; i < idx.length; i += 3) {
    const a = idx[i] * 3, b = idx[i + 1] * 3, c = idx[i + 2] * 3;
    const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
    const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    if (Math.hypot(nx, ny, nz) < 1e-9) continue;
    const cx = (p[a] + p[b] + p[c]) / 3, cy = (p[a + 1] + p[b + 1] + p[c + 1]) / 3, cz = (p[a + 2] + p[b + 2] + p[c + 2]) / 3;
    if (nx * cx + ny * cy + nz * cz > 0) outward++; else inward++;
  }
  assert.equal(inward, 0, `Found ${inward} inward-wound sphere triangles`);
  assert.ok(outward > 500);

  // Also verify bevelBox & torus positive signed volumes
  approx(signedVolume(geom.bevelBox(2, 3, 4, 0)), 24.0, 1e-3, 'bevelBox(2,3,4,0) volume');
  assert.ok(signedVolume(geom.torus(1.0, 0.3, 32, 16)) > 1.7, 'torus positive volume');
});

// 4. constrain.on() exact Y height accounting for BOTH subject & target half-heights (including rotated subject)
test('hardening[4]: constrain.on() computes exact Y height from both target top and subject bottom', () => {
  const res = solveConstraints(
    [
      { id: 'table', pos: [0, 0.6, 0], size: [4.0, 1.2, 2.0] }, // top = 1.2
      { id: 'vase', pos: [0, 0, 0], size: [0.6, 0.8, 0.6] },    // half-height = 0.4 -> center y = 1.6
      { id: 'rolled', pos: [1, 0, 0], rot: [0, 0, Math.PI / 2], size: [4.0, 1.0, 2.0] }, // rotated half-height = 2.0 -> center y = 3.2
    ],
    [
      constrain.on('vase', 'table'),
      constrain.on('rolled', 'table', { offset: [1, 0, 0] }),
    ],
  );
  approx(res.resolvedNodes.vase.pos[1], 1.6, 1e-5, 'vase center Y');
  approx(res.resolvedNodes.vase.worldBounds.min[1], 1.2, 1e-5, 'vase bottom Y');
  approx(res.resolvedNodes.rolled.pos[1], 3.2, 1e-5, 'rolled box center Y');
  approx(res.resolvedNodes.rolled.worldBounds.min[1], 1.2, 1e-5, 'rolled box bottom Y');
});

// 5. Animation STEP vs LINEAR exact midpoint values
test('hardening[5]: animation STEP holds start keyframe while LINEAR interpolates exact midpoints', () => {
  const stepClip = createAnimationClip('step_move', [{
    target: 'arm',
    path: 'translation',
    interpolation: 'STEP',
    times: [0, 1],
    values: [0, 0, 0, 10, 4, -6],
  }]);
  const linClip = createAnimationClip('lin_move', [{
    target: 'arm',
    path: 'translation',
    interpolation: 'LINEAR',
    times: [0, 1],
    values: [0, 0, 0, 10, 4, -6],
  }]);

  const sMid = sampleTrack(stepClip.tracks[0], 0.5);
  const sAlmost = sampleTrack(stepClip.tracks[0], 0.99);
  const sEnd = sampleTrack(stepClip.tracks[0], 1.0);
  approx(sMid[0], 0, 1e-6, 'STEP@0.5 x');
  approx(sMid[1], 0, 1e-6, 'STEP@0.5 y');
  approx(sAlmost[0], 0, 1e-6, 'STEP@0.99 x');
  approx(sEnd[0], 10, 1e-6, 'STEP@1.0 x');
  approx(sEnd[1], 4, 1e-6, 'STEP@1.0 y');
  approx(sEnd[2], -6, 1e-6, 'STEP@1.0 z');

  const lQtr = sampleTrack(linClip.tracks[0], 0.25);
  const lMid = sampleTrack(linClip.tracks[0], 0.5);
  approx(lQtr[0], 2.5, 1e-6, 'LINEAR@0.25 x');
  approx(lQtr[1], 1.0, 1e-6, 'LINEAR@0.25 y');
  approx(lQtr[2], -1.5, 1e-6, 'LINEAR@0.25 z');
  approx(lMid[0], 5.0, 1e-6, 'LINEAR@0.5 x');
  approx(lMid[1], 2.0, 1e-6, 'LINEAR@0.5 y');
  approx(lMid[2], -3.0, 1e-6, 'LINEAR@0.5 z');
});

// 6. glTF 2.0 material spec compliance: default metallic=1/roughness=1, BLEND opacity<1 & layer='wboit', OPAQUE alphaCutoff=0
test('hardening[6]: glTF material spec defaults (metallic=1, roughness=1), BLEND->wboit, OPAQUE->alphaCutoff=0', () => {
  const pos = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
  const bin = new Uint8Array(pos.buffer);
  const gltfJson = {
    asset: { version: '2.0' },
    scene: 0,
    scenes: [{ nodes: [0, 1, 2, 3] }],
    buffers: [{ byteLength: bin.byteLength }],
    bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: bin.byteLength }],
    accessors: [{ bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [0, 0, 0], max: [1, 1, 0] }],
    materials: [
      { name: 'opaque_mat', alphaMode: 'OPAQUE', pbrMetallicRoughness: { baseColorFactor: [0.8, 0.2, 0.2, 1] } },
      { name: 'blend_mat', alphaMode: 'BLEND', pbrMetallicRoughness: { baseColorFactor: [1, 0, 0, 0.35], metallicFactor: 0, roughnessFactor: 0.4 } },
      { name: 'mask_mat', alphaMode: 'MASK', alphaCutoff: 0.42, pbrMetallicRoughness: { baseColorFactor: [0.2, 0.8, 0.2, 1] } },
    ],
    meshes: [
      { name: 'default_mesh', primitives: [{ attributes: { POSITION: 0 } }] },
      { name: 'opaque_mesh', primitives: [{ attributes: { POSITION: 0 }, material: 0 }] },
      { name: 'blend_mesh', primitives: [{ attributes: { POSITION: 0 }, material: 1 }] },
      { name: 'mask_mesh', primitives: [{ attributes: { POSITION: 0 }, material: 2 }] },
    ],
    nodes: [
      { name: 'n_default', mesh: 0 },
      { name: 'n_opaque', mesh: 1 },
      { name: 'n_blend', mesh: 2 },
      { name: 'n_mask', mesh: 3 },
    ],
  };

  const asset = parseGLTF(gltfJson, bin);
  const byName = Object.fromEntries(asset.objects.map((o) => [o.name, o]));

  // Default material (no material index): glTF 2.0 spec requires metallic=1, roughness=1, OPAQUE, alphaCutoff=0
  assert.equal(byName.n_default.material.metallic, 1);
  assert.equal(byName.n_default.material.roughness, 1);
  assert.equal(byName.n_default.material.alphaCutoff, 0);
  assert.equal(byName.n_default.layer, 'opaque');

  // OPAQUE material: alphaCutoff=0, transparent=false, layer='opaque', doubleSided=false
  assert.equal(byName.n_opaque.material.alphaCutoff, 0);
  assert.equal(byName.n_opaque.material.alphaCutout, 0);
  assert.equal(byName.n_opaque.material.transparent, false);
  assert.equal(byName.n_opaque.material.doubleSided, false);
  assert.equal(byName.n_opaque.layer, 'opaque');

  // BLEND material: opacity < 1, transparent=true, layer='wboit'
  approx(byName.n_blend.material.opacity, 0.35, 1e-6, 'BLEND opacity');
  assert.equal(byName.n_blend.material.transparent, true);
  assert.equal(byName.n_blend.layer, 'wboit');

  // MASK material: alphaCutoff=0.42, layer='cutout'
  approx(byName.n_mask.material.alphaCutoff, 0.42, 1e-6, 'MASK alphaCutoff');
  assert.equal(byName.n_mask.layer, 'cutout');
});

// 7. Linter floating check detects floating box and passes grounded box
test('hardening[7]: lintScene flags floating box and passes grounded box', () => {
  const groundedScene = createScene({ preset: 'studio' });
  groundedScene.add('floor', geom.plane(10, 10), { id: 'fl', color: '#666666', roughness: 0.7 }, { pos: [0, 0, 0] });
  groundedScene.add('crate_ok', geom.bevelBox(1, 1, 1), { id: 'c1', color: '#886644', roughness: 0.6 }, { pos: [0, 0.5, 0] });

  const okLint = lintScene(groundedScene, { checkFraming: false, checkGrounding: true });
  assert.equal(
    okLint.diagnostics.filter((d) => d.code === 'FLOATING_GEOMETRY').length,
    0,
    `Grounded crate should have 0 FLOATING_GEOMETRY diagnostics: ${JSON.stringify(okLint.diagnostics)}`,
  );

  const floatingScene = createScene({ preset: 'studio' });
  floatingScene.add('floor', geom.plane(10, 10), { id: 'fl', color: '#666666', roughness: 0.7 }, { pos: [0, 0, 0] });
  floatingScene.add('crate_float', geom.bevelBox(1, 1, 1), { id: 'c2', color: '#886644', roughness: 0.6 }, { pos: [0, 4.0, 0] });

  const floatLint = lintScene(floatingScene, { checkFraming: false, checkGrounding: true });
  const floatDiags = floatLint.diagnostics.filter((d) => d.code === 'FLOATING_GEOMETRY');
  assert.ok(floatDiags.length >= 1, 'Expected FLOATING_GEOMETRY diagnostic for box hovering at y=4.0');
  assert.ok(floatDiags.some((d) => d.semanticId === 'crate_float'), 'Expected diagnostic to name crate_float');
});

// 8. Camera wheel zoom direction (positive deltaY zooms out / increases distance)
test('hardening[8]: OrbitCameraController positive wheel deltaY zooms out (increases distance)', () => {
  const listeners = new Map();
  const mockEl = {
    style: {},
    addEventListener(type, fn) { listeners.set(type, fn); },
    removeEventListener(type) { listeners.delete(type); },
    getBoundingClientRect() { return { left: 0, top: 0, width: 800, height: 600 }; },
  };
  const cam = new OrbitCameraController({ distance: 10, damping: 0, reducedMotion: true });
  cam.attach(mockEl);

  const onWheel = listeners.get('wheel');
  assert.equal(typeof onWheel, 'function', 'Expected wheel listener attached');

  // Scroll down (deltaY > 0) must zoom OUT (distance increases)
  let prevented = false;
  onWheel({ deltaY: 120, deltaMode: 0, preventDefault() { prevented = true; } });
  assert.equal(prevented, true);
  assert.ok(cam.desiredDistance > 10.05, `Expected positive deltaY to zoom out (>10), got ${cam.desiredDistance}`);

  // Scroll up (deltaY < 0) must zoom IN (distance decreases)
  const afterOut = cam.desiredDistance;
  onWheel({ deltaY: -240, deltaMode: 0, preventDefault() {} });
  assert.ok(cam.desiredDistance < afterOut && cam.desiredDistance < 10, `Expected negative deltaY to zoom in (<10), got ${cam.desiredDistance}`);
  cam.dispose();
});

// 9. Real Three.js r187 MeshoptDecoder bit-exact parity (v1 index + QUATERNION/OCTAHEDRAL) & Three.js GLTFExporter asset check
test('hardening[9]: bit-exact Three.js MeshoptDecoder (v1 fec=13/14 + filters) & real Three.js GLTFExporter skinned GLB', async () => {
  await MeshoptDecoder.ready;

  // 9A: v1 index buffer (header 0xe1) hitting fec=13 (last-1) and fec=14 (last+1) (DOC-2 / GLTF-6)
  const srcV1 = new Uint8Array([
    0xe1,             // meshopt index v1 header
    0xf0,             // tri 0: (0, 1, 2)
    0xff,             // tri 1: explicit codeaux 0xff + 3 vbytes -> (10, 11, 12), last=12
    0x0d,             // tri 2: fe=0, fec=13 -> last-1 = 11
    0x0e,             // tri 3: fe=0, fec=14 -> last+1 = 12
    0xff, 20, 2, 2,   // data bytes for tri 1
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  ]);
  const refIdx = new Uint8Array(12 * 2);
  MeshoptDecoder.decodeIndexBuffer(refIdx, 12, 2, srcV1);
  const gelIdx = decodeMeshoptIndexBuffer(srcV1, 12, 2);
  assert.deepEqual([...gelIdx], [...refIdx], 'Meshopt v1 index buffer must match Three.js MeshoptDecoder bit-for-bit');

  // 9B: QUATERNION (8B) and OCTAHEDRAL (4B & 8B) filters bit-exact against Three.js MeshoptDecoder
  const quatRaw = new Int16Array([
    2000, -1500, 3000, (12 << 2) | 3,
    -4000, 2500, -1000, (12 << 2) | 2,
    500, 500, 500, (10 << 2) | 1,
    -3000, -2000, 1000, (14 << 2) | 0,
  ]);
  const qEnc = encodeMeshoptVertexBuffer(new Uint8Array(quatRaw.buffer), 4, 8);
  const refQ = new Uint8Array(4 * 8);
  MeshoptDecoder.decodeGltfBuffer(refQ, 4, 8, qEnc, 'ATTRIBUTES', 'QUATERNION');
  const gelQ = applyMeshoptFilter(decodeMeshoptVertexBuffer(qEnc, 4, 8), 4, 8, 'QUATERNION');
  assert.deepEqual([...gelQ], [...refQ], 'Meshopt QUATERNION filter must match Three.js MeshoptDecoder bit-for-bit');

  const oct4Raw = new Int8Array([30, -40, 127, 1, -60, 50, 127, -1, 0, 0, 127, 1, 120, -120, 127, 1]);
  const o4Enc = encodeMeshoptVertexBuffer(new Uint8Array(oct4Raw.buffer), 4, 4);
  const refO4 = new Uint8Array(4 * 4);
  MeshoptDecoder.decodeGltfBuffer(refO4, 4, 4, o4Enc, 'ATTRIBUTES', 'OCTAHEDRAL');
  const gelO4 = applyMeshoptFilter(decodeMeshoptVertexBuffer(o4Enc, 4, 4), 4, 4, 'OCTAHEDRAL');
  assert.deepEqual([...gelO4], [...refO4], 'Meshopt OCTAHEDRAL 4B filter must match Three.js MeshoptDecoder bit-for-bit');

  const oct8Raw = new Int16Array([4000, -6000, 32767, 1, -12000, 9000, 32767, -1, 0, 0, 32767, 1, 20000, -15000, 32767, 1]);
  const o8Enc = encodeMeshoptVertexBuffer(new Uint8Array(oct8Raw.buffer), 4, 8);
  const refO8 = new Uint8Array(4 * 8);
  MeshoptDecoder.decodeGltfBuffer(refO8, 4, 8, o8Enc, 'ATTRIBUTES', 'OCTAHEDRAL');
  const gelO8 = applyMeshoptFilter(decodeMeshoptVertexBuffer(o8Enc, 4, 8), 4, 8, 'OCTAHEDRAL');
  assert.deepEqual([...gelO8], [...refO8], 'Meshopt OCTAHEDRAL 8B filter must match Three.js MeshoptDecoder bit-for-bit');

  // 9C: Real third-party Three.js r187 GLTFExporter binary GLB (opaque + BLEND + SkinnedMesh + AnimationClip)
  const hadFR = 'FileReader' in globalThis;
  const origFR = globalThis.FileReader;
  if (!hadFR) {
    globalThis.FileReader = class NodeFileReader {
      readAsArrayBuffer(blob) {
        blob.arrayBuffer().then((ab) => { this.result = ab; this.onloadend?.(); });
      }
      readAsDataURL(blob) {
        blob.arrayBuffer().then((ab) => {
          this.result = `data:${blob.type || 'application/octet-stream'};base64,${Buffer.from(ab).toString('base64')}`;
          this.onloadend?.();
        });
      }
    };
  }
  try {
    const tScene = new THREE.Scene();
    const box = new THREE.Mesh(
      new THREE.BoxGeometry(2, 1, 3),
      new THREE.MeshStandardMaterial({ color: 0x3366cc, roughness: 0.4, metalness: 0.8 }),
    );
    box.name = 'three_box';
    box.position.set(1, 2, -3);
    tScene.add(box);

    const ball = new THREE.Mesh(
      new THREE.SphereGeometry(0.5, 16, 12),
      new THREE.MeshStandardMaterial({ color: 0xff2222, transparent: true, opacity: 0.35, roughness: 0.5, metalness: 0.0 }),
    );
    ball.name = 'three_blend_ball';
    tScene.add(ball);

    const rootBone = new THREE.Bone(); rootBone.name = 'root_bone';
    const armBone = new THREE.Bone(); armBone.name = 'arm_bone'; armBone.position.set(0, 1, 0);
    rootBone.add(armBone);
    const skGeo = new THREE.BoxGeometry(0.4, 2, 0.4, 1, 4, 1);
    skGeo.translate(0, 1, 0);
    const posA = skGeo.attributes.position;
    const si = [], sw = [];
    for (let i = 0; i < posA.count; i++) {
      const w1 = Math.max(0, Math.min(1, posA.getY(i) / 2));
      si.push(0, 1, 0, 0); sw.push(1 - w1, w1, 0, 0);
    }
    skGeo.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(si, 4));
    skGeo.setAttribute('skinWeight', new THREE.Float32BufferAttribute(sw, 4));
    const skMesh = new THREE.SkinnedMesh(skGeo, new THREE.MeshStandardMaterial({ color: 0x88aa44 }));
    skMesh.name = 'three_arm';
    skMesh.add(rootBone);
    skMesh.bind(new THREE.Skeleton([rootBone, armBone]));
    tScene.add(skMesh);

    const q0 = new THREE.Quaternion();
    const q1 = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), Math.PI / 2);
    const clip = new THREE.AnimationClip('Wave', 1.0, [
      new THREE.QuaternionKeyframeTrack('arm_bone.quaternion', [0, 1], [q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w]),
    ]);

    const glbAb = await new Promise((resolve, reject) => {
      new GLTFExporter().parse(tScene, resolve, reject, { binary: true, animations: [clip] });
    });

    const asset = await loadGLB(glbAb);
    assert.equal(asset.objects.length, 3);
    const blendObj = asset.objects.find((o) => o.name === 'three_blend_ball');
    assert.ok(blendObj, 'Expected three_blend_ball object');
    assert.equal(blendObj.layer, 'wboit');
    approx(blendObj.material.opacity, 0.35, 1e-4, 'Three GLB BLEND opacity');

    // Documented skinned-GLB workflow MUST actually animate (catches DOC-1 / ANIM-01)
    assert.equal(asset.skins.length, 1);
    assert.equal(asset.skins[0].joints[0].name, 'root_bone');
    assert.equal(asset.skins[0].joints[1].name, 'arm_bone');
    const mixer = createAnimationMixer(createSkeleton(asset.skins[0].joints));
    asset.animations.forEach((c) => mixer.addClip(c));
    mixer.play('Wave');
    const m0 = new Float32Array(mixer.update(0).jointMatrices);
    const m5 = new Float32Array(mixer.update(0.5).jointMatrices);
    let maxDelta = 0;
    for (let i = 0; i < m0.length; i++) maxDelta = Math.max(maxDelta, Math.abs(m5[i] - m0[i]));
    assert.ok(maxDelta > 0.5, `Expected skinned Three.js GLB joint matrices to animate (>0.5), got ${maxDelta}`);
  } finally {
    if (!hadFR) delete globalThis.FileReader;
    else globalThis.FileReader = origFR;
  }
});

// 10. Runtime export parity & key .d.ts return shapes across ALL 15 subpaths (DOC-5)
test('hardening[10]: all 15 subpaths match .d.ts exports and declared runtime return shapes (DOC-5)', async () => {
  const pkg = JSON.parse(await fs.readFile(new URL('../package.json', import.meta.url), 'utf8'));
  const subpaths = Object.entries(pkg.exports).filter(([k]) => k !== './package.json');
  assert.equal(subpaths.length, 15, `Expected 15 subpath exports, got ${subpaths.length}`);

  const coreDts = await fs.readFile(new URL('../types/core.d.ts', import.meta.url), 'utf8');
  for (const [sub, cfg] of subpaths) {
    const mod = await import(new URL(`../${cfg.import}`, import.meta.url));
    const rtKeys = new Set(Object.keys(mod));
    let dts = await fs.readFile(new URL(`../${cfg.types}`, import.meta.url), 'utf8');
    if (sub === '.') dts += '\n' + coreDts;

    for (const k of rtKeys) {
      if (k === 'default') {
        assert.ok(dts.includes('export default'), `${sub}: missing default export in ${cfg.types}`);
      } else {
        assert.match(dts, new RegExp(`\\b${k}\\b`), `${sub}: runtime export "${k}" missing from ${cfg.types}`);
      }
    }
    const decls = [...dts.matchAll(/export\s+declare\s+(?:const|let|var|function|class)\s+([A-Za-z0-9_$]+)/g)].map((m) => m[1]);
    for (const d of new Set(decls)) {
      assert.ok(rtKeys.has(d), `${sub}: stale declaration "${d}" in ${cfg.types} not exported at runtime`);
    }
  }

  // Verify declared return shapes match runtime objects (DOC-5)
  const rig = createArticulatedRigFixture();
  assert.ok(rig.mesh && rig.skeleton && rig.waveClip && rig.clips && rig.mixer);
  const ik = applyTwoBoneIK(rig.skeleton, 0, 1, 2, [0.1, 0.8, 0.2]);
  assert.ok(ik.upperLocalQuat.length === 4 && ik.lowerLocalQuat.length === 4);

  const sc = createScene('coastal');
  sc.add('box', geom.bevelBox(1, 1, 1), { id: 'm', color: '#cc4422' });
  const glbAsset = await loadGLB(exportGLB(sc));
  assert.ok(Array.isArray(glbAsset.lights) && Array.isArray(glbAsset.cameras) && Array.isArray(glbAsset.warnings));
  assert.ok(Array.isArray(glbAsset.meshes[0].primitives));
  assert.ok('meshIndex' in glbAsset.nodes[0] && 'skinIndex' in glbAsset.nodes[0]);

  const port = analyzeThreeSource("import * as THREE from 'three';\nnew THREE.WebGLRenderer();\nnew THREE.MeshStandardMaterial();", 'a.js');
  assert.ok(Array.isArray(port.detectedImports) && Array.isArray(port.unknown) && port.savings && port.conversionHints.length > 0);
  const h0 = port.conversionHints[0];
  assert.ok(typeof h0.category === 'string' && typeof h0.line === 'number' && typeof h0.snippet === 'string' && typeof h0.replacement === 'string' && typeof h0.details === 'string');

  const fRes = compileField(({ pos, fbm }) => fbm(pos.mul(2), 4).add(fbm(pos.mul(3), 4)));
  assert.ok(fRes.hoistCandidates.length > 0);
  assert.ok(typeof fRes.hoistCandidates[0].estimatedCost === 'number' && 'channel' in fRes.hoistCandidates[0]);

  const sw = renderSoftware(sc, null, { width: 32, height: 32 });
  assert.equal(sw.stats.width, 32);
  assert.equal(sw.stats.height, 32);
  assert.equal(sw.stats.aov, 'beauty');
  const cov = analyzeCoverage(sw.pickIds, sw.idMap, { width: 32, height: 32 });
  assert.ok(cov.objects.length > 0);
  const c0 = cov.objects[0];
  assert.ok('visible' in c0 && 'occluded' in c0 && 'bbox' in c0 && 'bounds' in c0 && 'coverage' in c0);

  const ma = buildMeshletHierarchy(geom.sphere(1, 16, 12));
  assert.ok(ma.bounds.min.length === 3 && ma.bounds.max.length === 3 && ma.bounds.center.length === 3 && typeof ma.bounds.radius === 'number');
  const mCtrl = attachMeshletRuntime(null, { assets: [ma], instances: [{ pos: [0, 0, 0] }] });
  assert.equal(mCtrl.supported, false);
  mCtrl.dispose();

  const pFx = createParticleSystem(null, { preset: 'sparks', count: 64 });
  assert.equal(pFx.supported, false);
  pFx.dispose();

  assert.equal(Object.keys(ENVIRONMENT_PRESETS).length, 9);
  const env = normalizeEnvironment('overcast');
  for (const k of ['preset', 'sunDirection', 'sunDir', 'fogColor', 'windStrength', 'cyclorama', 'bloomStrength', 'shadowStrength']) {
    assert.ok(k in env, `normalizeEnvironment missing "${k}"`);
  }

  const sp = createSpatialWorld();
  assert.ok(sp.soa.flags instanceof Uint16Array && sp.soa.aabb instanceof Float32Array);
  assert.equal('active' in sp.soa, false);
  sp.dispose();
});

// 11. CSP-safe defineMaterial() (PKG-3): zero eager `new Function()` at definition time + interpreter fallback
test('hardening[11]: defineMaterial() is strict-CSP safe (lazy emitJS + AST interpreter fallback)', () => {
  // First compute reference output with normal Function available
  const refMat = defineMaterial(({ pos, fbm, mix, color }) => ({
    color: mix(color('#224466'), color('#dd8844'), fbm(pos.mul(2.5), 3)),
    roughness: 0.42,
    metallic: 0.15,
  }), { id: 'csp_ref' });
  const refOut = refMat.fieldGraph.cpu({ pos: [0.4, -0.3, 0.7] });

  const OrigFunction = globalThis.Function;
  let functionInvocations = 0;
  globalThis.Function = function CspBlockedFunction() {
    functionInvocations++;
    throw new EvalError('Refused to evaluate a string as JavaScript because unsafe-eval is not allowed');
  };
  try {
    const mat = defineMaterial(({ pos, fbm, mix, color }) => ({
      color: mix(color('#224466'), color('#dd8844'), fbm(pos.mul(2.5), 3)),
      roughness: 0.42,
      metallic: 0.15,
    }), { id: 'csp_strict' });

    // Defining the material MUST NOT invoke `new Function` eagerly (required for WebGPU/WebGL 2 under strict CSP)
    assert.equal(functionInvocations, 0, 'defineMaterial() must not eagerly invoke new Function()');
    assert.ok(mat.fieldGraph.wgsl.includes('g4_eval_material'));
    assert.ok(mat.fieldGraph.glsl.includes('g4_eval_material'));

    // Even calling CPU evaluation under strict CSP must fall back cleanly to the AST interpreter and match JIT!
    const cspOut = mat.fieldGraph.cpu({ pos: [0.4, -0.3, 0.7] });
    approx(cspOut.color[0], refOut.color[0], 1e-5, 'CSP fallback R');
    approx(cspOut.color[1], refOut.color[1], 1e-5, 'CSP fallback G');
    approx(cspOut.color[2], refOut.color[2], 1e-5, 'CSP fallback B');
    approx(cspOut.roughness, 0.42, 1e-6, 'CSP fallback roughness');
    approx(cspOut.metallic, 0.15, 1e-6, 'CSP fallback metallic');
  } finally {
    globalThis.Function = OrigFunction;
  }
});
