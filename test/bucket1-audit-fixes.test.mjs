// Regression suite for Bucket 1 FirstLight audit fixes (C1.1..C1.8, C1.10..C1.12, C1.14, C2.4, C2.7, C4).
import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { mat4 } from '../src/core/index.mjs';
import { defineMaterial } from '../src/field/public.mjs';
import { plane } from '../src/geom/index.mjs';
import { MESHLET_BVH_CULL_WGSL, buildMeshletHierarchy, buildTiledMeshletAssets } from '../src/meshlet/index.mjs';
import { buildMeshletCutoutShadowWgsl, buildMeshletCutoutPickWgsl, compileMeshletFieldEval } from '../src/meshlet/stats.mjs';
import { isVisBufferMaterialEligible } from '../src/meshlet/visbuffer.mjs';
import { testSphereHzbCpu, CULL_INSTANCES_WGSL } from '../src/gpu/cull-instances.mjs';
import { SS_CONTACT_SHADOW_WGSL } from '../src/gpu/post-shaders.mjs';
import { initTimestampProfilerOp, updateSunShadows } from '../src/gpu/renderer-ops.mjs';
import { buildCustomFieldPbrWgsl } from '../src/gpu/extra-shaders.mjs';
import { buildMrtAovWgsl } from '../src/gpu/cubemap-probes.mjs';
import { DynamicSkyBaker } from '../src/gpu/sky-baker.mjs';
import { loadMeshletWasm, isWasmLoaded } from '../src/wasm/index.mjs';

describe('Bucket 1 audit fixes', () => {
  it('C1.1: MESHLET_BVH_CULL_WGSL never evaluates atomicAdd inside select()', () => {
    assert.equal(/select\([^;]*atomicAdd/.test(MESHLET_BVH_CULL_WGSL), false);
    assert.ok(MESHLET_BVH_CULL_WGSL.includes('fn aV('));
  });

  it('C1.2: Reversed-Z Hi-Z uses relative guard so distant objects behind occluders cull cleanly', () => {
    assert.ok(MESHLET_BVH_CULL_WGSL.includes('hm*0.999-1e-7'));
    assert.ok(CULL_INSTANCES_WGSL.includes('occMin*0.999-1e-7'));

    const vp = mat4.multiply(
      mat4.perspectiveReversedZ(Math.PI / 3, 16 / 9, 0.05, 5000),
      mat4.lookAt([0, 0, 0], [0, 0, -1], [0, 1, 0]),
    );
    // In Reversed-Z with near=0.05, far=5000, an occluder at z=-800 has depth ~ 5.2e-5 (< old 1e-4 absolute bias!).
    const occDepth = (vp[10] * -800 + vp[14]) / (vp[11] * -800 + vp[15]);
    assert.ok(occDepth < 1e-4 && occDepth > 1e-6, `expected distant Reversed-Z depth < 1e-4, got ${occDepth}`);
    const fill = (w, h, v) => ({ w, h, data: new Float32Array(w * h).fill(v) });
    const hzb = { w: 16, h: 16, mips: 5, levels: [fill(16, 16, occDepth), fill(8, 8, occDepth), fill(4, 4, occDepth), fill(2, 2, occDepth), fill(1, 1, occDepth)] };

    // Sphere at z=-1500 behind the z=-800 occluder MUST be occluded now (previously missed because occDepth < 1e-4).
    const behind = testSphereHzbCpu(hzb, vp, 0.05, [0, 0, -1500], 5);
    assert.equal(behind.occluded, true);

    // Sphere at z=-800 (same depth as occluder) must NOT self-occlude.
    const same = testSphereHzbCpu(hzb, vp, 0.05, [0, 0, -800], 5);
    assert.equal(same.occluded, false);
  });

  it('C1.3 & C1.4 & C1.8: cull cache checks prevMatch, overflow is counted unconditionally, Pass-1 does not double-count occlusion stats', () => {
    const src = readFileSync(new URL('../src/meshlet/index.mjs', import.meta.url), 'utf8');
    assert.ok(src.includes('if (cullKey === lastCullKey && prevMatch) steadyCullHits++'));
    assert.ok(MESHLET_BVH_CULL_WGSL.includes('let ov=(r1-c1)+(r2-c2);if(ov>0u){atomicAdd(&da.st[10],ov);}'));
    assert.ok(MESHLET_BVH_CULL_WGSL.includes('if(tP&&!p2){pOc('));
    assert.ok(MESHLET_BVH_CULL_WGSL.includes('aS(8u,select(1u,nd.t&0x7fffffffu,(nd.t&0x80000000u)!=0u))'));
  });

  it('C1.5: SS_CONTACT_SHADOW_WGSL skips its origin texel and scales minimum bias with depth', () => {
    assert.ok(SS_CONTACT_SHADOW_WGSL.includes('if(sp.x==fp.x&&sp.y==fp.y){continue;}'));
    assert.ok(SS_CONTACT_SHADOW_WGSL.includes('df>max(0.006,z0*0.0025)'));
  });

  it('C1.6: VisBuffer rejects alphaCutoff materials and lazy meshlet cutout shadow/pick shaders discard', () => {
    assert.equal(isVisBufferMaterialEligible({ alphaCutoff: 0.5 }), false);
    assert.equal(isVisBufferMaterialEligible({ alphaCutoff: 0 }), true);
    const shWgsl = buildMeshletCutoutShadowWgsl();
    const pkWgsl = buildMeshletCutoutPickWgsl();
    assert.ok(shWgsl.includes('fn fs_meshlet_shadow') && shWgsl.includes('discard;'));
    assert.ok(pkWgsl.includes('fn fs_meshlet_pick') && pkWgsl.includes('discard;'));
  });

  it('C1.7: timestamp profiler includes contactShadow and ao slots in passTimingsMs and gpuFrameMs', async () => {
    const rawNs = new BigUint64Array(32);
    // Slot 4 opaque: 0.5 ms (500_000 ns), Slot 12 contactShadow: 0.2 ms, Slot 13..15 ao: 0.1+0.4+0.3 = 0.8 ms
    rawNs[8] = 1_000_000n; rawNs[9] = 1_500_000n;
    rawNs[24] = 1_500_000n; rawNs[25] = 1_700_000n;
    rawNs[26] = 1_700_000n; rawNs[27] = 1_800_000n;
    rawNs[28] = 1_800_000n; rawNs[29] = 2_200_000n;
    rawNs[30] = 2_200_000n; rawNs[31] = 2_500_000n;

    const mockDevice = {
      features: new Set(['timestamp-query']),
      createQuerySet: (d) => ({ ...d, destroy() {} }),
      createBuffer: (d) => ({
        ...d,
        mapState: 'unmapped',
        mapAsync: () => Promise.resolve(),
        getMappedRange: () => rawNs.buffer,
        unmap() {},
        destroy() {},
      }),
    };
    const prevBufUsage = globalThis.GPUBufferUsage;
    const prevMapMode = globalThis.GPUMapMode;
    globalThis.GPUBufferUsage = { QUERY_RESOLVE: 0x200, COPY_SRC: 4, COPY_DST: 8, MAP_READ: 1 };
    globalThis.GPUMapMode = { READ: 1 };
    try {
      const r = { device: mockDevice, opts: { timestampQueries: true }, _registerCache: (x) => x };
      const prof = initTimestampProfilerOp(r);
      assert.ok(prof);
      prof.beginFrame(1);
      assert.ok(prof.passWrites('opaque'));
      assert.ok(prof.passWrites('contactShadow'));
      assert.ok(prof.passWrites('aoPrefilter'));
      assert.ok(prof.passWrites('aoMain'));
      assert.ok(prof.passWrites('aoDenoise'));
      prof.resolve({ resolveQuerySet() {}, copyBufferToBuffer() {} });
      prof.readback();
      await Promise.resolve();
      await Promise.resolve();
      assert.equal(prof.passTimingsMs.opaque, 0.5);
      assert.equal(prof.passTimingsMs.contactShadow, 0.2);
      assert.equal(prof.passTimingsMs.ao, 0.8);
      assert.equal(prof.gpuFrameMs, 1.5);
      assert.equal(prof.gpuFrameSpanMs, 1.5);
      prof.destroy();
    } finally {
      globalThis.GPUBufferUsage = prevBufUsage;
      globalThis.GPUMapMode = prevMapMode;
    }
  });

  it('C1.10: Field-material cutout discards on both regular meshes and meshlets', () => {
    const mat = defineMaterial(({ uv, color }) => ({
      color: color('#3a7a3a'),
      roughness: 0.7,
      metallic: 0,
      opacity: uv.x,
    }), { id: 'leaf-cutout', alphaCutoff: 0.5 });
    const regWgsl = buildCustomFieldPbrWgsl(mat.fieldGraph.wgsl, 'mesh', mat.fieldGraph);
    assert.ok(regWgsl.includes('mt.optics.w>0.001&&cfA<mt.optics.w){discard;}'));
    const meshletEval = compileMeshletFieldEval(mat.fieldGraph.wgsl, mat.fieldGraph);
    assert.ok(meshletEval.body.includes('m.optics.w>0.001&&clamp(fo.opacity,0.0,1.0)<m.optics.w){discard;}'));
  });

  it('C1.11: updateSunShadows invalidates CSM cache when wind casters sway over time', () => {
    const idMat = new Float32Array(16);
    const r = {
      _sunMatrices: [new Float32Array(16), new Float32Array(16)],
      _sunPlanes: [new Float32Array(24), new Float32Array(24)],
      _lastSunDir: new Float32Array([0.3, 0.8, 0.5]),
      _lastSunMat0: new Float32Array(idMat),
      _lastSunMat1: new Float32Array(idMat),
      _lastShadowVer: 1,
      _lastShadowSize: 1024,
      _shadowSize: 1024,
      _shadowBounds: new Map(),
      _staticSunCount: 16,
      _sunShadowInvalid: false,
      _lastShadowTime: 1.0,
      _lastShadowWind: 3.0,
      _time: 1.05,
      _aside: false,
      _isTbdr: false,
      _working: () => [],
      _world: {
        shadowVersion: 1,
        shadowBox: () => ({ lo: [-5, 0, -5], hi: [5, 5, 5] }),
        lists: { shadow: [{ n: 1, hasWind: true }] },
        scatter: [],
      },
    };
    const env = { windSpeed: 3.0, shadowBounds: null, shadowRange: 25, shadowAutoUpdate: true };
    const res = updateSunShadows(r, env, [0.3, 0.8, 0.5], [0, 5, 10], [0, 0, 0], false, 0, 0, 0);
    assert.equal(res.sunDirty, true);
    assert.equal(r._staticSunCount, 0);
  });

  it('C1.12: Impostor MRT depth shader linearises orthographic projections linearly instead of perspective', () => {
    const wgsl = buildMrtAovWgsl([{ aov: 'depth', format: 'r32float' }]);
    assert.ok(wgsl.includes('let isOrtho = dot(wRow, wRow) < 1e-8;'));
    assert.ok(wgsl.includes('let orthoDepth = mix(farP, nearP, i.clip.z);'));
    assert.ok(wgsl.includes('select(perspDepth, orthoDepth, isOrtho)'));
  });

  it('C1.14: buildTiledMeshletAssets builds valid tiled assets without ReferenceError', () => {
    const terrain = plane(16, 16, 12, 12);
    const tiled = buildTiledMeshletAssets(terrain, { tiles: 2, forceJs: true });
    assert.ok(tiled.tileCount >= 1 && tiled.tileCount <= 4);
    assert.equal(tiled.assets.length, tiled.tileCount);
    assert.equal(tiled.instances.length, tiled.tileCount);
    assert.ok(tiled.assets[0].isClodDag);
  });

  it('C2.4: Disconnected un-reducible foliage triangles do not bloat DAG across 13 unreduced levels (JS & WASM)', async () => {
    // Build 400 disconnected tiny triangles (classic foliage card cloud where boundary locks prevent QEM collapses).
    const triCount = 400;
    const positions = new Float32Array(triCount * 9);
    const normals = new Float32Array(triCount * 9);
    const uvs = new Float32Array(triCount * 6);
    const indices = new Uint32Array(triCount * 3);
    for (let t = 0; t < triCount; t++) {
      const gx = (t % 20) * 0.5, gz = Math.floor(t / 20) * 0.5;
      const b = t * 9;
      positions[b] = gx; positions[b + 1] = 0; positions[b + 2] = gz;
      positions[b + 3] = gx + 0.2; positions[b + 4] = 0; positions[b + 5] = gz;
      positions[b + 6] = gx + 0.1; positions[b + 7] = 0.2; positions[b + 8] = gz + 0.1;
      for (let k = 0; k < 3; k++) { normals[b + k * 3 + 1] = 1; indices[t * 3 + k] = t * 3 + k; }
      uvs[t * 6 + 2] = 1; uvs[t * 6 + 4] = 0.5; uvs[t * 6 + 5] = 1;
    }
    const mesh = { positions, normals, uvs, indices };
    const jsAsset = buildMeshletHierarchy(mesh, { forceJs: true });
    assert.ok(jsAsset.stats.totalTriangles <= triCount * 1.5, `JS DAG bloated to ${jsAsset.stats.totalTriangles} tris for ${triCount} input tris`);
    assert.equal(jsAsset.stats.lodLevels, 1);

    await loadMeshletWasm().catch(() => null);
    if (isWasmLoaded().meshlet) {
      const wasmAsset = buildMeshletHierarchy(mesh, { forceJs: false });
      assert.ok(wasmAsset.stats.totalTriangles <= triCount * 1.5, `WASM DAG bloated to ${wasmAsset.stats.totalTriangles} tris for ${triCount} input tris`);
      assert.equal(wasmAsset.stats.lodLevels, 1);
    }
  });

  it('C2.7: DynamicSkyBaker avoids per-second rebakes when windSpeed is 0, and renderer gates skyBaker on consumers', () => {
    const baker = Object.create(DynamicSkyBaker.prototype);
    baker.disposed = false;
    baker.staticLutsBaked = true;
    baker.lastKey = '';
    baker.bgPf = [0, 1, 2, 3, 4, 5];
    const enc = { beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }) };
    const env = { preset: 'outdoor', sunDir: [0.3, 0.8, 0.5], sunIntensity: 3, cloudCoverage: 0.5, skyZenith: [0.2, 0.4, 0.8], skyHorizon: [0.6, 0.7, 0.9], windSpeed: 0 };
    assert.equal(baker.bakeIfNeeded(enc, env, 1.0, 0), true);
    assert.equal(baker.bakeIfNeeded(enc, env, 2.0, 0), false);
    assert.equal(baker.bakeIfNeeded(enc, { ...env, windSpeed: 2.5 }, 2.0, 0), true);

    const rendererSrc = readFileSync(new URL('../src/gpu/renderer.mjs', import.meta.url), 'utf8');
    assert.ok(rendererSrc.includes('const hasSkyConsumer ='));
  });

  it('C4: README and llms.txt accurately scope experimental DAG streaming and froxel volumetric fog', () => {
    const readme = readFileSync(new URL('../README.md', import.meta.url), 'utf8');
    const llms = readFileSync(new URL('../llms.txt', import.meta.url), 'utf8');
    assert.ok(readme.includes('static resident slabs'));
    assert.ok(llms.includes('static resident slabs'));
    assert.ok(llms.includes('CSM sun shadows, nearby lamp shafts, and smooth join to ordinary distance haze'));
  });
});
