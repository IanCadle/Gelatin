// Wave 2 Lane 2B regression tests:
//   GE-016, GE-028, GE-052: geometricAA, clearcoatMode, AOV_MODES/AOV_NAMES (diffuse/specular/motion)
//   GE-018: vertexScalar wiring in glFieldFs (WebGL 2) and renderSoftware
//   GE-082: walkBVH re-export from @gelatin/engine/sim
//   GE-086: SOFTWARE_ADAPTER_RE & openChrome({ requireHardware }) from @gelatin/engine/testing
//   GE-074, GE-078: ENGINE_VERSION, getBuildInfo, @gelatin/engine/frames, @gelatin/engine/stats
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  createScene, defineMaterial, ENGINE_VERSION as ROOT_ENGINE_VERSION, getBuildInfo as rootGetBuildInfo, renderSoftware, sphere,
} from '@gelatin/engine';
import { ENGINE_VERSION, getBuildInfo } from '@gelatin/engine/core';
import { buildTrimeshBVH, walkBVH } from '@gelatin/engine/sim';
import { openChrome, SOFTWARE_ADAPTER_RE } from '@gelatin/engine/testing';
import { createSharedGpuHarness, frameCounter, installTimestampProfiler } from '@gelatin/engine/frames';
import {
  abbaPairs, aggregatePairedMetric, evaluatePolicyR4, pairedSpeedupBootstrapCI, quantile, summarize,
} from '@gelatin/engine/stats';

import { AOV_MODES, AOV_NAMES, aovName, MATERIAL_KEYS, normalizeMaterial } from '../src/core/index.mjs';
import { glFieldFs, packGlMat } from '../src/viewer/viewer-io.mjs';
import { WebGl2FallbackRenderer } from '../src/viewer/webgl2.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

function makeQuadMesh() {
  return {
    positions: new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]),
    uvs: new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]),
    indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
  };
}

// ----------------------------------------------------------------------------
// 1. GE-016 & GE-028: geometricAA + clearcoatMode in core, WebGL 2 pack, & Software
// ----------------------------------------------------------------------------
test('GE-016 & GE-028: geometricAA and clearcoatMode normalize cleanly and honor additive clearcoat', () => {
  assert.ok(MATERIAL_KEYS.has('geometricAA'), 'MATERIAL_KEYS must include geometricAA');
  assert.ok(MATERIAL_KEYS.has('clearcoatMode'), 'MATERIAL_KEYS must include clearcoatMode');

  const issues = [];
  const report = (e) => issues.push(e);

  const def = normalizeMaterial({}, report);
  assert.equal(def.geometricAA, true, 'geometricAA defaults to true');
  assert.equal(def.clearcoatMode, 'layered', 'clearcoatMode defaults to "layered"');
  assert.equal(issues.length, 0);

  const custom = normalizeMaterial({ geometricAA: false, clearcoatMode: 'ADDITIVE' }, report);
  assert.equal(custom.geometricAA, false);
  assert.equal(custom.clearcoatMode, 'additive');
  assert.equal(issues.length, 0);

  const bad = normalizeMaterial({ clearcoatMode: 'bogus' }, report);
  assert.equal(bad.clearcoatMode, 'layered', 'invalid clearcoatMode falls back to "layered"');
  assert.ok(issues.some((e) => e.key === 'clearcoatMode' && e.code === 'INVALID_NAME'), 'invalid clearcoatMode reports INVALID_NAME');

  // WebGL 2 material uniform packing (M[14].z = index 58)
  const packedLayered = packGlMat(def, []);
  const packedAdditive = packGlMat(custom, []);
  assert.equal(packedLayered[58], 0);
  assert.equal(packedAdditive[58], 1);

  // Software renderer honors clearcoatMode: 'additive' (no base Fresnel attenuation under clearcoat)
  const env = { preset: 'studio', sunDir: [0.85, 0.25, 0.46], sunIntensity: 4.0, ambientIntensity: 0.05, softboxes: [] };
  const cam = { eye: [-2.2, 0, 1.8], target: [0, 0, 0], fovY: Math.PI / 4 };
  const sLayer = createScene(env);
  sLayer.add('q', makeQuadMesh(), { color: [0.9, 0.85, 0.8], roughness: 0.9, clearcoat: 1.0, clearcoatRoughness: 0.4, clearcoatMode: 'layered' });
  const sAdd = createScene(env);
  sAdd.add('q', makeQuadMesh(), { color: [0.9, 0.85, 0.8], roughness: 0.9, clearcoat: 1.0, clearcoatRoughness: 0.4, clearcoatMode: 'additive' });
  const fLayer = renderSoftware(sLayer, cam, { width: 48, height: 36 });
  const fAdd = renderSoftware(sAdd, cam, { width: 48, height: 36 });
  const mid = (18 * 48 + 24) * 4;
  assert.ok(fAdd.rgba[mid] > fLayer.rgba[mid], `additive clearcoat must keep full base diffuse (${fLayer.rgba[mid]} -> ${fAdd.rgba[mid]})`);
});

// ----------------------------------------------------------------------------
// 2. GE-052: AOV_MODES / AOV_NAMES (diffuse=8, specular=9, motion=10)
// ----------------------------------------------------------------------------
test('GE-052: AOV_MODES preserves 0..7, appends diffuse/specular/motion, and renders cleanly in Software & WebGL 2', () => {
  assert.deepEqual(AOV_MODES, {
    beauty: 0, albedo: 1, normal: 2, roughness: 3, curvature: 4, cavity: 5, depth: 6, pickId: 7,
    diffuse: 8, specular: 9, motion: 10,
  });
  assert.deepEqual(AOV_NAMES, ['beauty', 'albedo', 'normal', 'roughness', 'curvature', 'cavity', 'depth', 'pickId', 'diffuse', 'specular', 'motion']);
  assert.equal(aovName(8), 'diffuse');
  assert.equal(aovName(9), 'specular');
  assert.equal(aovName(10), 'motion');
  assert.equal(aovName('DIFFUSE'), 'diffuse');
  assert.equal(aovName('SPECULAR'), 'specular');
  assert.equal(aovName('MOTION'), 'motion');

  const env = { preset: 'studio', sunDir: [0, 0, 1], sunIntensity: 4.0, ambientIntensity: 0.15, softboxes: [] };
  const cam = { eye: [0, 0, 3.2], target: [0, 0, 0], fovY: Math.PI / 4 };
  const centerLuma = (f) => {
    const o = (Math.floor(f.height / 2) * f.width + Math.floor(f.width / 2)) * 4;
    return 0.2126 * f.rgba[o] + 0.7152 * f.rgba[o + 1] + 0.0722 * f.rgba[o + 2];
  };

  // Pure metal: specular bright, diffuse ~0
  const sMetal = createScene(env);
  sMetal.add('m', makeQuadMesh(), { color: [0.95, 0.85, 0.7], roughness: 0.15, metallic: 1.0 });
  const fMetalDiff = renderSoftware(sMetal, cam, { width: 48, height: 36, aov: 'diffuse' });
  const fMetalSpec = renderSoftware(sMetal, cam, { width: 48, height: 36, aov: 'specular' });
  assert.ok(centerLuma(fMetalDiff) < 5, `metallic diffuse AOV should be ~0, got ${centerLuma(fMetalDiff)}`);
  assert.ok(centerLuma(fMetalSpec) > 120, `metallic specular AOV should be bright, got ${centerLuma(fMetalSpec)}`);

  // Matte dielectric: diffuse bright, specular dim
  const sMatte = createScene(env);
  sMatte.add('d', makeQuadMesh(), { color: [0.9, 0.2, 0.15], roughness: 0.95, metallic: 0.0 });
  const fMatteDiff = renderSoftware(sMatte, cam, { width: 48, height: 36, aov: 'diffuse' });
  const fMatteSpec = renderSoftware(sMatte, cam, { width: 48, height: 36, aov: 'specular' });
  assert.ok(centerLuma(fMatteDiff) > centerLuma(fMatteSpec) + 30, 'matte dielectric diffuse AOV must exceed specular AOV');

  // Motion AOV: neutral zero-motion (0.5, 0.5, 0) => [127..128, 127..128, 0]
  const fMotion = renderSoftware(sMatte, cam, { width: 32, height: 24, aov: 'motion' });
  const mo = (12 * 32 + 16) * 4;
  assert.ok(Math.abs(fMotion.rgba[mo] - 128) <= 1 && Math.abs(fMotion.rgba[mo + 1] - 128) <= 1 && fMotion.rgba[mo + 2] === 0,
    `motion AOV must encode neutral zero motion, got [${fMotion.rgba.slice(mo, mo + 3)}]`);

  // WebGL 2 FallbackRenderer accepts diffuse/specular/motion AOV modes cleanly
  const r = new WebGl2FallbackRenderer({ width: 32, height: 24 });
  assert.equal(r.setAOVMode('diffuse'), true);
  assert.equal(r.aovMode, 'diffuse');
  assert.equal(r.setAOVMode(9), true);
  assert.equal(r.aovMode, 'specular');
  assert.equal(r.setAOVMode('motion'), true);
  assert.equal(r.aovMode, 'motion');
});

// ----------------------------------------------------------------------------
// 3. GE-018: vertexScalar wiring in glFieldFs (WebGL 2) & renderSoftware
// ----------------------------------------------------------------------------
test('GE-018: vertexScalar input compiles cleanly in glFieldFs (WebGL 2) and evaluates to 0.0 in renderSoftware', () => {
  const src = `
struct G4FieldInput { vec3 pos; vec3 normal; vec2 uv; float vertexScalar; };
struct G4MaterialOut { vec3 color; float roughness; float metallic; };
G4MaterialOut g4_eval_material(G4FieldInput i) {
  return G4MaterialOut(vec3(0.4 + i.vertexScalar, 0.5, 0.6), 0.3, 0.0);
}`;
  const glsl = glFieldFs(src, []);
  assert.ok(glsl.includes('G4FieldInput((wp+RTE.xyz),G,uv0,0.)'), `glFieldFs must pass 0. for vertexScalar; got:\n${glsl}`);
  assert.ok(glsl.includes('A!=0&&A!=8&&A!=9'), 'glFieldFs must route diffuse/specular AOVs through surface()');

  // Software path: fieldInput.vertexScalar is a finite 0 number
  let seenScalar = null;
  const mat = {
    id: 'w2_vscalar',
    unlit: true,
    fieldGraph: {
      cpu(inp) {
        seenScalar = inp.vertexScalar;
        const v = Number.isFinite(inp.vertexScalar) ? inp.vertexScalar : 1;
        return { color: [0.2 + v, 0.6, 0.8], roughness: 0.5, metallic: 0, clearcoat: 0, emissive: [0, 0, 0] };
      },
    },
  };
  const s = createScene({ preset: 'studio' });
  s.add('q', makeQuadMesh(), mat);
  const f = renderSoftware(s, { eye: [0, 0, 3.2], target: [0, 0, 0] }, { width: 32, height: 24, aov: 'albedo' });
  assert.equal(seenScalar, 0, 'renderSoftware must supply vertexScalar = 0');
  const o = (12 * 32 + 16) * 4;
  assert.ok(f.rgba[o + 2] > 200, 'renderSoftware vertexScalar field material must render cleanly');

  // End-to-end compiled defineMaterial using b.vertexScalar on both glFieldFs & renderSoftware
  const dm = defineMaterial((b) => ({
    color: b.vec3(b.add(0.25, b.vertexScalar), 0.5, 0.75),
    roughness: b.clamp(b.add(0.4, b.vertexScalar), 0.05, 1.0),
  }), { id: 'w2_dm_vscalar', unlit: true });
  const dmGlsl = glFieldFs(dm.fieldGraph.glsl, dm.fieldGraph.uniforms ?? []);
  assert.ok(dmGlsl.includes('0.') && dmGlsl.includes('vertexScalar'), 'glFieldFs must wire compiled defineMaterial vertexScalar');
  const sDm = createScene({ preset: 'studio' });
  sDm.add('q', makeQuadMesh(), dm);
  const fDm = renderSoftware(sDm, { eye: [0, 0, 3.2], target: [0, 0, 0] }, { width: 32, height: 24, aov: 'albedo' });
  assert.ok(fDm.rgba[o] > 120 && fDm.rgba[o] < 150 && fDm.rgba[o + 2] > 215, 'compiled defineMaterial(vertexScalar) must render cleanly in renderSoftware');
});

// ----------------------------------------------------------------------------
// 4. GE-082: walkBVH exported from @gelatin/engine/sim
// ----------------------------------------------------------------------------
test('GE-082: walkBVH is exported from @gelatin/engine/sim with near-first order, getLimit pruning, and reentrancy', () => {
  assert.equal(typeof walkBVH, 'function');
  const m = sphere(1, 12, 8);
  const bvh = buildTrimeshBVH(m.positions, m.indices);

  // Full visit covers every triangle exactly once
  const seen = new Set();
  walkBVH(bvh, () => 0, (start, end) => {
    for (let i = start; i < end; i++) seen.add(bvh.triOrder[i]);
  });
  assert.equal(seen.size, bvh.triCount, 'walkBVH must visit all triangles when test() >= 0');

  // Early stop when onLeaf returns false
  let leaves = 0;
  walkBVH(bvh, () => 0, () => { leaves++; return false; });
  assert.equal(leaves, 1, 'returning false from onLeaf must stop traversal immediately');

  // Reentrant nested walkBVH inside onLeaf + getLimit pop-pruning
  let outerLeaves = 0;
  let innerTris = 0;
  let limit = Infinity;
  const distToOrigin = (node) => {
    const a = node * 3;
    const dx = Math.max(bvh.bvhMin[a], 0, -bvh.bvhMax[a]);
    const dy = Math.max(bvh.bvhMin[a + 1], 0, -bvh.bvhMax[a + 1]);
    const dz = Math.max(bvh.bvhMin[a + 2], 0, -bvh.bvhMax[a + 2]);
    return Math.hypot(dx, dy, dz);
  };
  walkBVH(bvh, distToOrigin, (s0, e0) => {
    outerLeaves++;
    if (outerLeaves === 1) {
      walkBVH(bvh, () => 0, (s1, e1) => { innerTris += (e1 - s1); });
      limit = 0; // prune all remaining nodes with dist >= 0
    }
    assert.ok(e0 > s0);
  }, () => limit);
  assert.equal(outerLeaves, 1, 'getLimit tightening to 0 must pop-prune remaining stacked nodes');
  assert.equal(innerTris, bvh.triCount, 'nested reentrant walkBVH must not corrupt outer traversal stack');
});

// ----------------------------------------------------------------------------
// 5. GE-086: SOFTWARE_ADAPTER_RE & openChrome({ requireHardware })
// ----------------------------------------------------------------------------
test('GE-086: @gelatin/engine/testing exports SOFTWARE_ADAPTER_RE and validates requireHardware', async () => {
  assert.ok(SOFTWARE_ADAPTER_RE instanceof RegExp);
  for (const sw of ['Google SwiftShader', 'Microsoft Basic Render Driver', 'ANGLE (Microsoft, Direct3D11 WARP)', 'llvmpipe (LLVM 17.0)']) {
    assert.equal(SOFTWARE_ADAPTER_RE.test(sw), true, `SOFTWARE_ADAPTER_RE must match "${sw}"`);
  }
  for (const hw of ['NVIDIA GeForce RTX 3060', 'AMD Radeon RX 7900 XTX', 'Apple M3 Max', 'Intel Arc A770']) {
    assert.equal(SOFTWARE_ADAPTER_RE.test(hw), false, `SOFTWARE_ADAPTER_RE must not match hardware "${hw}"`);
  }
  await assert.rejects(
    () => openChrome({ cpu: true, requireHardware: true }),
    /cpu and requireHardware cannot both be true/i,
  );
});

// ----------------------------------------------------------------------------
// 6. GE-074 & GE-078: ENGINE_VERSION, getBuildInfo, @gelatin/engine/frames & /stats
// ----------------------------------------------------------------------------
test('GE-074 & GE-078: ENGINE_VERSION, getBuildInfo, @gelatin/engine/frames, and @gelatin/engine/stats exports work cleanly', async () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(ROOT, 'package.json'), 'utf8'));
  assert.equal(ENGINE_VERSION, pkg.version);
  assert.equal(ROOT_ENGINE_VERSION, ENGINE_VERSION);
  const infoA = getBuildInfo();
  const infoB = rootGetBuildInfo();
  assert.deepEqual(infoA, { name: '@gelatin/engine', version: pkg.version, wasmAbiVersion: 7 });
  assert.deepEqual(infoB, infoA);
  assert.notEqual(infoA, infoB, 'getBuildInfo() returns a fresh object snapshot');

  // @gelatin/engine/frames
  assert.equal(typeof installTimestampProfiler, 'function');
  assert.equal(typeof createSharedGpuHarness, 'function');
  assert.equal(typeof frameCounter, 'function');
  const prof = installTimestampProfiler({ features: new Set() });
  assert.equal(prof.hasTimestamps, false);
  assert.equal(prof.summary().timestampedFrames, 0);

  class MockQueue { submit() {} async onSubmittedWorkDone() {} }
  const fc = frameCounter(MockQueue);
  const q = new MockQueue();
  const res = await fc.time(q, 3, () => { q.submit(); return true; });
  assert.equal(res.frames, 3);
  assert.ok(res.wallMsPerFrame > 0 && res.uncappedFps > 0);

  // @gelatin/engine/stats
  assert.equal(quantile([1, 2, 3, 4, 5], 0.5), 3);
  const s = summarize([10, 20, 30, 40, 50]);
  assert.equal(s.median, 30);
  assert.equal(s.mean, 30);
  assert.deepEqual(abbaPairs(2), [['gelatin', 'three'], ['three', 'gelatin']]);
  const ci = pairedSpeedupBootstrapCI([10, 10, 10, 10], [2, 2, 2, 2], { resamples: 200 });
  assert.equal(ci.medianRatio, 5);
  const agg = aggregatePairedMetric([10, 12], [2, 2.4], { resamples: 200 });
  assert.equal(agg.n, 2);
  assert.equal(evaluatePolicyR4({ wallRatio: 3.5, wallCi95: [3.1, 3.9] }).passed, true);
});
