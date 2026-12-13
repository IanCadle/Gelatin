import test from 'node:test';
import assert from 'node:assert/strict';

import {
  MESHLET_VERTEX_STRIDE_FLOATS,
  MESHLET_VERTEX_STRIDE_BYTES,
  MESHLET_DESC_FLOATS,
  MESHLET_DESC_BYTES,
  MESHLET_INSTANCE_BYTES,
  MESHLET_VIZ_MODES,
  MESHLET_OBJECT_CULL_WGSL,
  MESHLET_CULL_WGSL,
  MESHLET_SHADOW_WGSL,
  MESHLET_RENDER_WGSL,
  HIZ_COPY_WGSL,
  HIZ_DOWN_WGSL,
  buildMeshletHierarchy,
  evaluateMeshletCutCPU,
  attachMeshletRuntime,
} from '../src/meshlet/index.mjs';
import { createHighPolyMeshletDemoMesh } from './helpers/dense-mesh.mjs';

// WGSL reserved keywords (Spec §14.2) that must NEVER appear as bare identifiers
const WGSL_RESERVED_WORDS = [
  'meta', 'active', 'asm', 'bf16', 'cast', 'catch', 'class', 'co_await', 'co_return', 'co_yield',
  'coherent', 'column_major', 'common', 'compile', 'compile_fragment', 'concept', 'const_cast',
  'consteval', 'constexpr', 'constinit', 'crate', 'debugger', 'decltype', 'delete', 'demote',
  'demote_to_helper', 'do', 'dynamic_cast', 'enum', 'explicit', 'export', 'extends', 'extern',
  'external', 'fallthrough', 'filter', 'final', 'finally', 'friend', 'from', 'fxgroup', 'get',
  'goto', 'groupshared', 'highp', 'impl', 'implements', 'import', 'inline', 'instanceof',
  'interface', 'layout', 'lowp', 'macro', 'macro_rules', 'match', 'mediump', 'mod', 'module',
  'move', 'mut', 'mutable', 'namespace', 'new', 'nil', 'noexcept', 'noinline', 'nointerpolation',
  'noperspective', 'null', 'nullptr', 'of', 'operator', 'package', 'packoffset', 'partition',
  'pass', 'patch', 'pixelfragment', 'precise', 'precision', 'premerge', 'priv', 'protected',
  'pub', 'public', 'readonly', 'ref', 'regardless', 'register', 'reinterpret_cast', 'require',
  'resource', 'restrict', 'self', 'set', 'shared', 'sizeof', 'smooth', 'snorm', 'static',
  'static_assert', 'static_cast', 'std', 'subroutine', 'super', 'target', 'template', 'this',
  'thread_local', 'throw', 'trait', 'try', 'type', 'typedef', 'typeid', 'typename', 'typeof',
  'union', 'unless', 'unorm', 'unsafe', 'unsized', 'use', 'using', 'varying', 'virtual',
  'volatile', 'wgsl', 'where', 'with', 'writeonly', 'yield',
];

function stripWgslComments(code) {
  return code.replace(/\/\/[^\n]*/g, '').replace(/\/\*[\s\S]*?\*\//g, '');
}

test('meshlet QEM: deterministic multi-LOD simplification, strictly monotonic errors & tight 2M-tri LOD cut', () => {
  const mesh = createHighPolyMeshletDemoMesh({
    preset: 'sculpture',
    segmentsU: 128,
    segmentsV: 120,
    radius: 1.15,
    tube: 0.42,
    detailAmp: 0.09,
  });

  const a1 = buildMeshletHierarchy(mesh, { maxTrisPerMeshlet: 64, maxLodLevels: 6 });
  const a2 = buildMeshletHierarchy(mesh, { maxTrisPerMeshlet: 64, maxLodLevels: 6 });

  assert.equal(a1.stats.lodLevels, 6);
  assert.equal(a1.stats.totalMeshlets, a2.stats.totalMeshlets);
  assert.deepEqual(a1.stats.perLodTriangles, a2.stats.perLodTriangles);
  assert.deepEqual(a1.stats.perLodMeshlets, a2.stats.perLodMeshlets);
  assert.deepEqual(Array.from(a1.meshletDescriptors), Array.from(a2.meshletDescriptors));

  // Strictly decreasing triangles and strictly monotonic LOD errors
  assert.equal(a1.lodRanges[0].minErr, 0);
  for (let l = 1; l < a1.stats.lodLevels; l++) {
    assert.ok(a1.stats.perLodTriangles[l] < a1.stats.perLodTriangles[l - 1], `LOD ${l} tris must decrease`);
    assert.ok(a1.lodRanges[l].minErr > a1.lodRanges[l - 1].minErr, `LOD ${l} error must strictly increase`);
    assert.ok(
      a1.lodRanges[l].minErr >= a1.lodRanges[l - 1].minErr * 1.15 - 1e-7,
      `LOD ${l} error must satisfy >= 1.15x monotonic spacing`,
    );
  }

  // Every meshlet descriptor has valid finite bounds, cone, and strictly monotonic lodError < parentError
  const f32 = a1.meshletDescriptors;
  const u32 = a1.meshletDescriptorsU32;
  for (let m = 0; m < a1.stats.totalMeshlets; m++) {
    const o = m * 20;
    assert.ok(Number.isFinite(f32[o + 3]) && f32[o + 3] > 0);
    assert.ok(Number.isFinite(f32[o + 12]) && Number.isFinite(f32[o + 13]));
    assert.ok(f32[o + 12] >= 0 && f32[o + 12] < f32[o + 13]);
    const tc = u32[o + 17];
    assert.ok(tc >= 1 && tc <= 64);
    assert.ok(u32[o + 16] + tc * 3 <= a1.triangleIndices.length);
  }

  // Verify 16-instance gallery cuts sharply on close/mid/far views
  const insts = [];
  for (let i = 0; i < 16; i++) {
    const col = i % 4, row = (i / 4) | 0;
    insts.push({ pos: [col * 4.2 - 6.3, 0, row * 4.2 - 6.3], rot: [0, ((col * 7 + row * 13) % 12) * (Math.PI / 6), 0] });
  }
  const cutClose = evaluateMeshletCutCPU(a1, insts, { eye: [0, 2.2, 9.6], target: [0, 0, 2.1], fov: 48 }, { errorThresholdPx: 1.5 });
  const cutMid = evaluateMeshletCutCPU(a1, insts, { eye: [0, 12.5, 19.5], target: [0, 0, 0], fov: 48 }, { errorThresholdPx: 1.5 });
  const cutFar = evaluateMeshletCutCPU(a1, insts, { eye: [0, 28, 56], target: [0, 0, 0], fov: 48 }, { errorThresholdPx: 1.5 });

  assert.ok(cutClose.visibleTriangles > 0 && cutClose.visibleTriangles < cutClose.lod0Triangles * 0.35);
  assert.ok(cutMid.visibleTriangles < cutClose.visibleTriangles);
  assert.ok(cutFar.visibleTriangles < cutMid.visibleTriangles);
});

test('meshlet QEM: preserves open borders, silhouettes, normals & UV coordinates across LODs', () => {
  const size = 24.0;
  const canyon = createHighPolyMeshletDemoMesh({ preset: 'canyon', targetTriangles: 16000, size });
  const asset = buildMeshletHierarchy(canyon, { maxTrisPerMeshlet: 64, maxLodLevels: 5 });

  assert.equal(asset.stats.lodLevels, 5);

  // Inspect LOD 2 vertices: check UV-to-world correlation and border retention
  const lod2 = asset.lodRanges[2];
  const vd = asset.vertexData;
  const idx = asset.triangleIndices;
  const u32 = asset.meshletDescriptorsU32;
  let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
  let maxUvErr = 0, badNormals = 0, vertSamples = 0;

  for (let m = lod2.start; m < lod2.start + lod2.count; m++) {
    const mo = m * 20, iOff = u32[mo + 16], tc = u32[mo + 17];
    for (let k = 0; k < tc * 3; k++) {
      const vo = idx[iOff + k] * 12;
      const x = vd[vo], z = vd[vo + 2];
      const nx = vd[vo + 3], ny = vd[vo + 4], nz = vd[vo + 5];
      const u = vd[vo + 6], v = vd[vo + 7];
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;

      // For canyon, ideal UV is ((x / size) + 0.5) * 8, ((z / size) + 0.5) * 8
      const expU = (x / size + 0.5) * 8;
      const expV = (z / size + 0.5) * 8;
      const uvErr = Math.hypot(u - expU, v - expV);
      if (uvErr > maxUvErr) maxUvErr = uvErr;

      const nl = Math.hypot(nx, ny, nz);
      if (!Number.isFinite(nl) || Math.abs(nl - 1) > 0.05) badNormals++;
      vertSamples++;
    }
  }

  assert.ok(vertSamples > 100);
  assert.equal(badNormals, 0, 'All simplified QEM normals must remain unit-length');
  // Boundary penalty keeps outer perimeter pinned at [-12, +12]
  assert.ok(Math.abs(minX - (-size * 0.5)) < 0.25, `Expected minX near -12, got ${minX}`);
  assert.ok(Math.abs(maxX - (size * 0.5)) < 0.25, `Expected maxX near +12, got ${maxX}`);
  assert.ok(Math.abs(minZ - (-size * 0.5)) < 0.25, `Expected minZ near -12, got ${minZ}`);
  assert.ok(Math.abs(maxZ - (size * 0.5)) < 0.25, `Expected maxZ near +12, got ${maxZ}`);
  // UVs interpolated accurately along edge collapses
  assert.ok(maxUvErr < 0.25, `Expected tight UV preservation on LOD 2, maxUvErr=${maxUvErr}`);
});

test('meshlet WGSL: all shaders non-empty, free of WGSL reserved words & properly bound', () => {
  const shaders = {
    MESHLET_OBJECT_CULL_WGSL,
    MESHLET_CULL_WGSL,
    MESHLET_SHADOW_WGSL,
    MESHLET_RENDER_WGSL,
    HIZ_COPY_WGSL,
    HIZ_DOWN_WGSL,
  };

  const reservedRe = new RegExp(`\\b(${WGSL_RESERVED_WORDS.join('|')})\\b`, 'g');

  for (const [name, code] of Object.entries(shaders)) {
    assert.equal(typeof code, 'string', `${name} must be a string`);
    assert.ok(code.trim().length > 64, `${name} must be non-empty WGSL`);
    const clean = stripWgslComments(code);
    const hits = clean.match(reservedRe);
    assert.equal(hits, null, `${name} must not contain WGSL reserved words, found: ${hits?.join(', ')}`);
  }

  // Render shader inherits full PBR shading include at @group(0) and places meshlet buffers at @group(1)
  assert.ok(MESHLET_RENDER_WGSL.includes('shadePbrSurface('));
  assert.ok(MESHLET_RENDER_WGSL.includes('albedoTex'));
  assert.ok(MESHLET_RENDER_WGSL.includes('normalTex'));
  assert.ok(MESHLET_RENDER_WGSL.includes('ormTex'));
  assert.ok(MESHLET_RENDER_WGSL.includes('shadowMap'));
  assert.ok(MESHLET_RENDER_WGSL.includes('clusterGrid'));
  assert.ok(MESHLET_RENDER_WGSL.includes('@group(1)@binding(0)'));
  assert.ok(MESHLET_RENDER_WGSL.includes('meshletMaterials'));
  assert.ok(!MESHLET_RENDER_WGSL.includes('fn xPos(i:MeshletInstanceGpu'));

  // Shadow shader uses vs_meshlet_shadow + u_cascade + shadowViewProj0/1 (no select on mat4x4f!)
  assert.ok(MESHLET_SHADOW_WGSL.includes('fn vs_meshlet_shadow'));
  assert.ok(MESHLET_SHADOW_WGSL.includes('u_cascade'));
  assert.ok(MESHLET_SHADOW_WGSL.includes('shadowViewProj0'));
  assert.ok(MESHLET_SHADOW_WGSL.includes('shadowViewProj1'));
  assert.ok(!/select\s*\([^)]*shadowViewProj/.test(MESHLET_SHADOW_WGSL));

  // Hi-Z shaders use texture_depth_2d and r32float storage texture
  assert.ok(HIZ_COPY_WGSL.includes('texture_depth_2d'));
  assert.ok(HIZ_COPY_WGSL.includes('r32float'));
  assert.ok(HIZ_DOWN_WGSL.includes('r32float'));
  assert.ok(MESHLET_OBJECT_CULL_WGSL.includes('isHiZOccluded'));
  assert.ok(MESHLET_CULL_WGSL.includes('isHiZOccluded'));
});

test('meshlet runtime API: options, toggles, materialIndex/overrides, shadow pass & Hi-Z lifecycle', async () => {
  assert.equal(MESHLET_VERTEX_STRIDE_FLOATS, 12);
  assert.equal(MESHLET_VERTEX_STRIDE_BYTES, 48);
  assert.equal(MESHLET_DESC_FLOATS, 20);
  assert.equal(MESHLET_DESC_BYTES, 80);
  assert.equal(MESHLET_INSTANCE_BYTES, 96);
  assert.deepEqual(MESHLET_VIZ_MODES, { beauty: 0, clusters: 1, lod: 2 });

  const mesh = createHighPolyMeshletDemoMesh({ preset: 'sculpture', targetTriangles: 2048 });
  const asset = buildMeshletHierarchy(mesh, { maxLodLevels: 4 });

  // 1. CPU/headless 3-argument call & state toggles
  const cpuRt = attachMeshletRuntime(null, asset, {
    instances: [{ pos: [0, 0, 0], materialIndex: 2, color: '#d4a359', roughness: 0.25, metallic: 0.9 }],
    occlusionCulling: true,
    castShadow: false,
  });
  assert.equal(cpuRt.attached, false);
  assert.equal(cpuRt.getState().occlusionCulling, true);
  assert.equal(cpuRt.getState().castShadow, false);
  assert.equal(cpuRt.setCastShadow(true), true);
  assert.equal(cpuRt.setOcclusionCulling(false), false);
  assert.equal(cpuRt.getState().castShadow, true);
  assert.equal(cpuRt.getState().occlusionCulling, false);
  cpuRt.dispose();

  // 2. Full mock WebGPU renderer verifying PBR mainScene bind group, shadow pass, Hi-Z build & dispose cleanup
  const prevShaderStage = globalThis.GPUShaderStage;
  const prevBufUsage = globalThis.GPUBufferUsage;
  const prevTexUsage = globalThis.GPUTextureUsage;
  globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
  globalThis.GPUBufferUsage = { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 64, STORAGE: 128, INDIRECT: 256 };
  globalThis.GPUTextureUsage = { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 };

  try {
    const destroyedBuffers = [];
    const destroyedTextures = [];
    const createdTextures = [];
    const computePasses = new Map();
    const renderPasses = new Map();
    const shadowPasses = new Map();
    const depthResolveCalls = [];
    const shadowBoundsCalls = [];
    const removedPasses = [];
    let hiZDispatches = 0;

    const mockDevice = {
      createBuffer(desc) {
        const b = { ...desc, destroyed: false, destroy() { if (!this.destroyed) { this.destroyed = true; destroyedBuffers.push(this); } } };
        return b;
      },
      createTexture(desc) {
        const t = {
          ...desc, destroyed: false,
          createView(v) { return { tex: t, viewDesc: v }; },
          destroy() { if (!this.destroyed) { this.destroyed = true; destroyedTextures.push(this); } },
        };
        createdTextures.push(t);
        return t;
      },
      createBindGroupLayout(desc) { return { desc }; },
      createPipelineLayout(desc) { return { desc }; },
      createShaderModule(desc) { return { code: desc.code }; },
      createComputePipeline(desc) { return { kind: 'compute', entryPoint: desc.compute.entryPoint }; },
      createBindGroup(desc) { return { desc }; },
    };
    const mockQueue = { writeBuffer() {}, writeTexture() {} };

    let mockDepthView = { id: 'depth_v1' };
    let hasPrevDepth = false;
    const prevVP = new Float32Array(16); prevVP[0] = prevVP[5] = prevVP[10] = prevVP[15] = 1;

    const mockRenderer = {
      backend: 'webgpu', width: 1280, height: 720,
      addComputePass(desc) {
        const bgl = mockDevice.createBindGroupLayout({ entries: desc.bindGroupLayoutEntries });
        const resources = desc.createResources({ device: mockDevice, queue: mockQueue, bindGroupLayout: bgl, renderer: mockRenderer });
        const entry = { ...desc, resources };
        computePasses.set(desc.id, entry);
        return entry;
      },
      addRenderPass(desc) {
        const bgl = mockDevice.createBindGroupLayout({ entries: desc.bindGroupLayoutEntries });
        const resources = desc.createResources({ device: mockDevice, queue: mockQueue, bindGroupLayout: bgl, renderer: mockRenderer });
        const entry = { ...desc, resources };
        renderPasses.set(desc.id, entry);
        return entry;
      },
      addShadowPass(desc) {
        const bgl = mockDevice.createBindGroupLayout({ entries: desc.bindGroupLayoutEntries });
        const resources = desc.createResources({ device: mockDevice, queue: mockQueue, bindGroupLayout: bgl, renderer: mockRenderer });
        const entry = { ...desc, resources };
        shadowPasses.set(desc.id, entry);
        return entry;
      },
      removeCustomPass(id) {
        removedPasses.push(id);
        for (const m of [computePasses, renderPasses, shadowPasses]) {
          if (m.has(id)) { m.get(id).resources?.destroy?.(); m.delete(id); }
        }
      },
      addPickPass(desc) {
        const bgl = mockDevice.createBindGroupLayout({ entries: desc.bindGroupLayoutEntries });
        desc.createResources({ device: mockDevice, queue: mockQueue, bindGroupLayout: bgl, renderer: mockRenderer });
      },
      registerShadowBounds(id, getBounds) { shadowBoundsCalls.push(getBounds()); },
      unregisterShadowBounds() {},
      sceneMaterial: (i) => ({ slot: i, look: {} }),
      pbrBaker: {},
      requestDepthResolve(on) { depthResolveCalls.push(on); },
      getResolvedDepthView() { return mockDepthView; },
      getPrevViewProj() { return prevVP; },
      hasValidPrevDepth() { return hasPrevDepth; },
    };

    const rt = attachMeshletRuntime(mockRenderer, asset, {
      id: 'hero',
      instances: [
        { pos: [-2, 0, 0], materialIndex: 1 },
        { pos: [2, 0, 0], color: '#c08040', roughness: 0.3, metallic: 0.85 },
      ],
      castShadow: true,
      occlusionCulling: true,
    });

    assert.equal(rt.attached, true);
    assert.ok(computePasses.has('hero-cull'));
    assert.ok(renderPasses.has('hero-draw'));
    assert.ok(shadowPasses.has('hero_shadow'));

    // Main render pass must use includeMainSceneBindGroup: true
    assert.equal(renderPasses.get('hero-draw').includeMainSceneBindGroup, true);
    assert.ok(shadowBoundsCalls.length >= 1, 'the shadow maps are told how far the meshlets reach');
    assert.deepEqual(depthResolveCalls, [true]);

    // Shadow draw respects setCastShadow(bool)
    let shadowDraws = 0;
    const mockPass = { setBindGroup() {}, drawIndirect() { shadowDraws++; } };
    shadowPasses.get('hero_shadow').draw(mockPass, { cascadeIndex: 0 });
    assert.equal(shadowDraws, 1);
    rt.setCastShadow(false);
    shadowPasses.get('hero_shadow').draw(mockPass, { cascadeIndex: 0 });
    assert.equal(shadowDraws, 1);

    // Hi-Z pyramid builds on frame 1+ when hasPrevDepth is true and recreates only on resize
    const cullPass = computePasses.get('hero-cull');
    const mockEnc = {
      beginComputePass() {
        let curPipe = null;
        return {
          setPipeline(p) { curPipe = p; },
          setBindGroup() {},
          dispatchWorkgroupsIndirect() {},
          dispatchWorkgroups() { if (curPipe?.entryPoint?.startsWith('cs_hiz')) hiZDispatches++; },
          end() {},
        };
      },
    };

    // Frame 0 (no prev depth -> 0 Hi-Z dispatches)
    cullPass.updateUniforms({ queue: mockQueue, width: 1280, height: 720, camera: {} });
    cullPass.beforeDispatch({ encoder: mockEnc });
    assert.equal(hiZDispatches, 0);

    // Frame 1 (prev depth valid -> builds 512x256 10-mip Hi-Z pyramid!)
    hasPrevDepth = true;
    cullPass.updateUniforms({ queue: mockQueue, width: 1280, height: 720, camera: {} });
    cullPass.beforeDispatch({ encoder: mockEnc });
    assert.equal(hiZDispatches, 10, 'Expected 1 copy + 9 downsample dispatches for 512x256 Hi-Z pyramid');
    const hizTex = createdTextures.find((t) => t.size[0] === 512 && t.size[1] === 256);
    assert.ok(hizTex && hizTex.format === 'r32float' && hizTex.mipLevelCount === 10);

    // Toggling occlusionCulling off releases depth resolve & skips Hi-Z dispatches
    rt.setOcclusionCulling(false);
    assert.deepEqual(depthResolveCalls, [true, false]);
    const prevDispatches = hiZDispatches;
    cullPass.updateUniforms({ queue: mockQueue, width: 1280, height: 720, camera: {} });
    cullPass.beforeDispatch({ encoder: mockEnc });
    assert.equal(hiZDispatches, prevDispatches);

    // Dispose cleans up all passes, dummy Hi-Z texture, and Hi-Z pyramid texture
    rt.dispose();
    assert.ok(removedPasses.includes('hero_shadow'));
    assert.ok(removedPasses.includes('hero-draw'));
    assert.ok(removedPasses.includes('hero-cull'));
    assert.ok(createdTextures.every((t) => t.destroyed), 'All Hi-Z & dummy textures must be destroyed on dispose');
    assert.ok(destroyedBuffers.length >= 12);
  } finally {
    globalThis.GPUShaderStage = prevShaderStage;
    globalThis.GPUBufferUsage = prevBufUsage;
    globalThis.GPUTextureUsage = prevTexUsage;
  }
});
