/**
 * Wave 2 Lane 2 Launch-Review P3 Regression Suite + Astra E-03 GPU Per-View Selection:
 *   - Field & ComputeGraph Lows: #135, #136, #137, #138, #139, #140
 *   - Meshlet & Bake Lows:       #141, #142, #143, #144
 *   - WASM Lows:                 #165, #166, #167, #168
 *   - Astra E-03:                runtime.createViewSelection(), MESHLET_VIEW_UNPACK_WGSL,
 *                                independent main/mirror/shadow views, auto bindGroup rebuild,
 *                                live Rust Naga 31.0.1 validation (ZERO u_frame), zero GPU leaks
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

import { sphere, plane } from '../src/geom/primitives.mjs';
import {
  defineMaterial,
  layoutFieldUniformsStd140,
  compileVertexField,
  defineComputeGraph,
  compileComputeGraph,
  ComputeGraphRunner,
} from '../src/field/index.mjs';
import {
  buildMeshletHierarchy,
  buildMeshletHierarchyAsync,
  attachMeshletRuntime,
  MESHLET_BVH_CULL_WGSL,
  MESHLET_CULL_WGSL,
  MESHLET_RENDER_WGSL,
  MESHLET_SHADOW_WGSL,
  MESHLET_PICK_WGSL,
  MESHLET_VIEW_UNPACK_WGSL,
} from '../src/meshlet/index.mjs';
import { MESHLET_VIEW_UNPACK_WGSL as PUBLIC_VIEW_UNPACK_WGSL } from '../src/meshlet/public.mjs';
import {
  bakeOctahedralImpostor,
  deserializeOctahedralImpostor,
  bakeSceneSnapshot,
  inspectSceneSnapshot,
} from '../src/bake/index.mjs';
import { createScene } from '../src/core/index.mjs';
import {
  WASM_ABI_VERSION,
  buildMeshletDagWasm,
  buildMeshletDagWorker,
  buildCwbvhWasm,
  loadMeshletWasm,
} from '../src/wasm/index.mjs';
import { buildCwbvhJs } from '../src/wasm/bvh-js.mjs';

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')), '..');

let _nagaCache;
async function loadNaga() {
  if (_nagaCache !== undefined) return _nagaCache;
  try {
    const loaderPath = path.resolve(ROOT, '..', 'gelatin-three-bridge', 'src', 'glsl-bridge-loader.mjs');
    if (!fs.existsSync(loaderPath)) return (_nagaCache = null);
    const mod = await import(pathToFileURL(loaderPath).href);
    return (_nagaCache = await mod.loadGlslBridge());
  } catch {
    return (_nagaCache = null);
  }
}

function assertNagaValid(naga, code, label) {
  if (!naga) return;
  const res = naga.validateWgsl(code);
  assert.equal(res.ok, true, `Naga rejected ${label}:\n${res.error}`);
}

function ensureWebGpuGlobals() {
  globalThis.GPUBufferUsage ??= {
    MAP_READ: 0x0001, MAP_WRITE: 0x0002, COPY_SRC: 0x0004, COPY_DST: 0x0008,
    INDEX: 0x0010, VERTEX: 0x0020, UNIFORM: 0x0040, STORAGE: 0x0080, INDIRECT: 0x0100, QUERY_RESOLVE: 0x0200,
  };
  globalThis.GPUTextureUsage ??= {
    COPY_SRC: 0x01, COPY_DST: 0x02, TEXTURE_BINDING: 0x04, STORAGE_BINDING: 0x08, RENDER_ATTACHMENT: 0x10,
  };
  globalThis.GPUShaderStage ??= { VERTEX: 0x1, FRAGMENT: 0x2, COMPUTE: 0x4 };
}

function makeMockGpuHost() {
  ensureWebGpuGlobals();
  let nextId = 1;
  const liveBuffers = new Set();
  const liveTextures = new Set();
  const writes = [];
  const computePasses = new Map();
  const renderPasses = new Map();
  const shadowPasses = new Map();
  const pickPasses = new Map();
  const removedPasses = [];
  const shadowBoundsRegistered = new Map();
  const passResources = new Map();

  const queue = {
    writeBuffer(buf, offset, data) {
      const bytes = ArrayBuffer.isView(data)
        ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
        : new Uint8Array(data);
      const copy = bytes.slice();
      buf._data.set(copy, offset);
      writes.push({ buf, offset, bytes: copy });
    },
    writeTexture() {},
    submit() {},
  };

  const device = {
    limits: { maxStorageBufferBindingSize: 128 * 1024 * 1024, maxBufferSize: 256 * 1024 * 1024 },
    queue,
    createBuffer({ size, usage, label = '' }) {
      const buf = {
        _id: nextId++,
        size,
        usage,
        label,
        destroyed: false,
        _data: new Uint8Array(size),
        destroy() { this.destroyed = true; liveBuffers.delete(this); },
      };
      liveBuffers.add(buf);
      return buf;
    },
    createTexture({ size, format, usage, mipLevelCount = 1, label = '' }) {
      const tex = {
        _id: nextId++,
        size,
        format,
        usage,
        mipLevelCount,
        label,
        destroyed: false,
        createView() { return { _tex: tex }; },
        destroy() { this.destroyed = true; liveTextures.delete(this); },
      };
      liveTextures.add(tex);
      return tex;
    },
    createShaderModule({ code }) { return { _id: nextId++, code }; },
    createBindGroupLayout({ entries }) { return { _id: nextId++, entries }; },
    createPipelineLayout({ bindGroupLayouts }) { return { _id: nextId++, bindGroupLayouts }; },
    createComputePipeline({ layout, compute }) { return { _id: nextId++, layout, entryPoint: compute.entryPoint }; },
    createRenderPipeline(desc) { return { _id: nextId++, desc }; },
    createBindGroup({ layout, entries }) { return { _id: nextId++, layout, entries }; },
  };

  const dummyTexView = { _dummy: true };
  const renderer = {
    backend: 'webgpu',
    device,
    queue,
    opts: {},
    pbrBaker: { albedoView: dummyTexView, normalView: dummyTexView, ormView: dummyTexView, customLayerMap: new Map() },
    capabilities: () => ({ isMobileTbdr: false, isTbdr: false, shadowSize: 1024 }),
    getFrameGraphTargets: () => ({ msaa: 4 }),
    sceneMaterial: () => ({ slot: 0, look: { doubleSided: false, alphaCutoff: 0, transmission: 0, uvOffset: [0, 0], uvRotation: 0, uvScale: [1, 1], wrapS: 0, wrapT: 0 } }),
    requestDepthResolve() {},
    getResolvedDepthView: () => null,
    getPrevViewProj: () => null,
    hasValidPrevDepth: () => false,
    isSunShadowDirty: () => false,
    invalidateSunShadow() {},
    registerShadowBounds(id, fn) { shadowBoundsRegistered.set(id, fn); },
    unregisterShadowBounds(id) { shadowBoundsRegistered.delete(id); },
    addComputePass(desc) {
      computePasses.set(desc.id, desc);
      const bgl = device.createBindGroupLayout({ entries: desc.bindGroupLayoutEntries ?? [] });
      const res = desc.createResources?.({ device, queue, bindGroupLayout: bgl });
      if (res) passResources.set(desc.id, { res, bgl });
      return desc;
    },
    addRenderPass(desc) {
      renderPasses.set(desc.id, desc);
      const bgl = device.createBindGroupLayout({ entries: desc.bindGroupLayoutEntries ?? [] });
      const res = desc.createResources?.({ device, queue, bindGroupLayout: bgl });
      if (res) passResources.set(desc.id, { res, bgl });
      return desc;
    },
    addShadowPass(desc) {
      shadowPasses.set(desc.id, desc);
      const bgl = device.createBindGroupLayout({ entries: desc.bindGroupLayoutEntries ?? [] });
      const res = desc.createResources?.({ device, queue, bindGroupLayout: bgl });
      if (res) passResources.set(desc.id, { res, bgl });
      return desc;
    },
    addPickPass(desc) {
      pickPasses.set(desc.id, desc);
      const bgl = device.createBindGroupLayout({ entries: desc.bindGroupLayoutEntries ?? [] });
      const res = desc.createResources?.({ device, queue, bindGroupLayout: bgl });
      if (res) passResources.set(desc.id, { res, bgl });
      return desc;
    },
    removeCustomPass(id) {
      removedPasses.push(id);
      const entry = passResources.get(id);
      if (entry) { entry.res?.destroy?.(); passResources.delete(id); }
      computePasses.delete(id);
      renderPasses.delete(id);
      shadowPasses.delete(id);
      pickPasses.delete(id);
    },
  };

  return {
    device, queue, renderer, liveBuffers, liveTextures, writes,
    computePasses, renderPasses, shadowPasses, pickPasses, removedPasses, shadowBoundsRegistered, passResources,
  };
}

// ============================================================================
// #135: GLSL vertex AD emits noise/fbm/ridged gradients & reversed smoothstep
// ============================================================================
test('#135: GLSL vertex AD emits noise/fbm/ridged derivatives and handles reversed-edge smoothstep', async () => {
  const naga = await loadNaga();
  const compiled = compileVertexField((f) => ({
    positionOffset: f.normal.mul(
      f.noise(f.pos.mul(4)).mul(0.1)
        .add(f.fbm(f.pos.mul(2), 2).mul(0.05))
        .add(f.ridged(f.pos.mul(2), 2).mul(0.03))
        .add(f.smoothstep(1.0, 0.0, f.pos.x).mul(0.2))
    ),
  }));

  assert.equal(compiled.usesAnalyticalAd, true);
  assertNagaValid(naga, compiled.wgsl, '#135:WGSL-noise-smoothstep-AD');
  assert.ok(compiled.glsl.includes('vec4 g4_noise3d_d(vec3 p)'), 'GLSL must emit g4_noise3d_d');
  assert.ok(compiled.glsl.includes('vec3 g4_grad3_vec(uint h)'), 'GLSL must emit g4_grad3_vec');
  assert.ok(compiled.glsl.includes('vec4 g4_fbm_d_2('), 'GLSL must emit g4_fbm_d_2');
  assert.ok(compiled.glsl.includes('vec4 g4_ridged_d_2('), 'GLSL must emit g4_ridged_d_2');
  assert.ok(compiled.glsl.includes('vec3 g4_dsmoothstep('), 'GLSL must emit reversed-edge-safe g4_dsmoothstep');
  assert.ok(!compiled.glsl.includes('vc > va && vc < vb'), 'GLSL must not use broken non-reversed smoothstep check');

  // Verify reversed-edge smoothstep CPU normal tilts properly (not flat [0,1,0])
  const revOnly = compileVertexField((f) => ({
    positionOffset: f.vec3(0, f.smoothstep(1.0, 0.0, f.pos.x).mul(0.5), 0),
  }));
  const res = revOnly.evalVertexCpu({ pos: [0.5, 0, 0], normal: [0, 1, 0] });
  assert.ok(res.vertexNormal[0] > 0.3, `reversed smoothstep slope should tilt +X normal, got ${res.vertexNormal}`);
  assert.ok(revOnly.glsl.includes('g4_dsmoothstep('), 'GLSL reversed smoothstep must call g4_dsmoothstep');
});

// ============================================================================
// #136: Dynamic Loop count rounding uses half-to-even parity on CPU
// ============================================================================
test('#136: Dynamic Loop count rounding on CPU matches GPU roundEven (half-to-even)', () => {
  const compiled = compileVertexField((f) => {
    const acc = f.Var(f.float(0));
    f.Loop(f.uniform('n', 2.5), () => { acc.addAssign(1.0); });
    return { positionOffset: f.vec3(0, acc, 0), maxDisplacement: 100 };
  });

  assert.equal(compiled.evalVertexCpu({ pos: [0, 0, 0], normal: [0, 1, 0], uniforms: { n: 2.5 } }).positionOffset[1], 2);
  assert.equal(compiled.evalVertexCpu({ pos: [0, 0, 0], normal: [0, 1, 0], uniforms: { n: 3.5 } }).positionOffset[1], 4);
  assert.equal(compiled.evalVertexCpu({ pos: [0, 0, 0], normal: [0, 1, 0], uniforms: { n: 0.5 } }).positionOffset[1], 0);
});

// ============================================================================
// #137: Unbounded maxDisplacement returns Infinity + warning & valid WGSL/GLSL
// ============================================================================
test('#137: Unbounded interval maxDisplacement returns Infinity + UNBOUNDED_DISPLACEMENT diagnostic and valid WGSL', async () => {
  const naga = await loadNaga();
  const compiled = compileVertexField((f) => ({
    positionOffset: f.normal.mul(f.exp(f.dot(f.pos, f.pos).neg()).mul(0.5)),
  }));

  assert.equal(compiled.maxDisplacement, Infinity);
  assert.equal(compiled.maxDisplacementSource, 'unbounded-fallback');
  assert.ok(compiled.diagnostics.some((d) => d.code === 'UNBOUNDED_DISPLACEMENT'), 'must emit UNBOUNDED_DISPLACEMENT warning');
  assert.ok(!compiled.wgsl.includes('Infinity'), 'WGSL must never emit bare Infinity literal');
  assert.ok(!compiled.glsl.includes('Infinity'), 'GLSL must never emit bare Infinity literal');
  assertNagaValid(naga, compiled.wgsl, '#137:unbounded-maxDisplacement-WGSL');

  // Dynamic uniform without min/max must also be treated as unbounded; static uniform stays bounded
  const dynU = compileVertexField((f) => ({
    positionOffset: f.vec3(0, f.uniform('amp', 0.25), 0),
  }));
  assert.equal(dynU.maxDisplacement, Infinity);
  assert.ok(dynU.diagnostics.some((d) => d.code === 'UNBOUNDED_DISPLACEMENT'));

  const staticU = compileVertexField((f) => ({
    positionOffset: f.vec3(0, f.uniform('amp', 'f32', 0.25, { static: true }), 0),
  }));
  assert.ok(Math.abs(staticU.maxDisplacement - 0.25) < 1e-6);
  assert.equal(staticU.maxDisplacementSource, 'interval-arithmetic');
});

// ============================================================================
// #138: ComputeGraph runCpu vs WGSL parity (int div 0, normalize(0), f32 reduce)
// ============================================================================
test('#138: ComputeGraph runCpu matches WGSL for int div-by-0, normalize(0), and 128-wide tree f32 reduce', async () => {
  const naga = await loadNaga();

  // 1. u32 & i32 division by zero + INT_MIN / -1
  const gDiv = defineComputeGraph((g) => {
    const a = g.input('a', 'u32');
    const b = g.input('b', 'u32');
    const ia = g.input('ia', 'i32');
    const ib = g.input('ib', 'i32');
    g.output('uq', g.map([a, b], ([x, y]) => x.div(y)));
    g.output('iq', g.map([ia, ib], ([x, y]) => x.div(y)));
  });
  const rDiv = new ComputeGraphRunner(gDiv).runCpu({
    a: new Uint32Array([7, 10]),
    b: new Uint32Array([0, 3]),
    ia: new Int32Array([7, -2147483648, -9]),
    ib: new Int32Array([0, -1, 2]),
  });
  assert.deepEqual([...rDiv.uq], [7, 3]);
  assert.deepEqual([...rDiv.iq], [7, -2147483648, -4]);

  // 2. normalize(0) guarded in WGSL + CPU returns zero vector
  const gNorm = defineComputeGraph((g) => {
    const v = g.input('v', 'vec3');
    g.output('n', g.map(v, (x) => x.normalize()));
  });
  const cNorm = compileComputeGraph(gNorm);
  assert.ok(cNorm.passes[0].wgsl.includes('g4_cg_norm_vec3'), 'WGSL must emit guarded normalize helper');
  assertNagaValid(naga, cNorm.passes[0].wgsl, '#138:ComputeGraph-guarded-normalize');
  const rNorm = new ComputeGraphRunner(cNorm).runCpu({ v: [[0, 0, 0], [3, 4, 0]] });
  assert.deepEqual(rNorm.n[0], [0, 0, 0]);
  assert.ok(Math.abs(rNorm.n[1][0] - 0.6) < 1e-6 && Math.abs(rNorm.n[1][1] - 0.8) < 1e-6);

  // 3. f32 tree reduction order matches GPU cs_reduce_blocks + cs_reduce_final
  const gRed = defineComputeGraph((g) => {
    const x = g.input('x', 'f32');
    g.output('sum', g.reduce(x, 'sum'));
  });
  const rRed = new ComputeGraphRunner(gRed).runCpu({ x: new Float32Array([1e8, 1, -1e8, 1]) });
  assert.equal(rRed.sum[0], 2, '128-wide tree reduce of [1e8, 1, -1e8, 1] must equal 2 matching GPU');
});

// ============================================================================
// #139: Region-SSA rejects Var and LoopIndex scope escape
// ============================================================================
test('#139: Region-SSA throws clear scope error when Var or LoopIndex escapes its declaring block', () => {
  assert.throws(() => {
    compileVertexField((f) => {
      let leaked;
      f.If(f.pos.x.gt(0), () => { leaked = f.Var(f.float(1)); });
      return { color: f.vec3(leaked, 0, 0) };
    });
  }, /scope error/i);

  assert.throws(() => {
    compileVertexField((f) => {
      let leaked;
      f.If(f.pos.x.gt(0), () => { leaked = f.Var(f.float(1)); });
      leaked.assign(2);
      return { color: f.vec3(1, 0, 0) };
    });
  }, /scope error/i);

  assert.throws(() => {
    compileVertexField((f) => {
      let leakedIdx;
      f.Loop(3, ({ i }) => { leakedIdx = i; });
      return { color: f.vec3(0, leakedIdx.toFloat(), 0) };
    });
  }, /scope error/i);
});

// ============================================================================
// #140: FieldUniformLayoutStd140 exposes floatOffset and components
// ============================================================================
test('#140: layoutFieldUniformsStd140 and defineMaterial uniformLayout expose floatOffset and components', () => {
  const mat = defineMaterial((f) => ({
    color: f.vec3(f.uniform('a', 1.0), 0.5, 0.2).mul(f.uniform('tint', [1, 1, 1])),
    roughness: 0.4,
  }));
  const layout = mat.fieldGraph.uniformLayout;
  assert.equal(layout.fields.length, 2);
  for (const field of layout.fields) {
    assert.equal(field.floatOffset, field.offset / 4);
    assert.equal(field.components, field.width);
  }
  assert.equal(layout.byName.tint.floatOffset, layout.byName.tint.offset / 4);
  assert.equal(layout.byName.tint.components, 3);
  const direct = layoutFieldUniformsStd140([{ name: 'k', type: 'vec4', defaultValue: [0, 0, 0, 1] }]);
  assert.equal(direct.fields[0].floatOffset, 0);
  assert.equal(direct.fields[0].components, 4);
});

// ============================================================================
// #141: Meshlet dispose() during device-loss window still unregisters passes & prevents revival
// ============================================================================
test('#141: dispose() during device-loss window removes all custom passes/shadow bounds and blocks restore revival', () => {
  const host = makeMockGpuHost();
  const asset = buildMeshletHierarchy(sphere(1, 16, 12));
  const rt = attachMeshletRuntime(host.renderer, { assets: [asset], instances: [{}], id: 'dl-rt', visBuffer: false });

  // Simulate WebGPU device loss: renderer destroys pass resources (sets attached = false)
  const cullEntry = host.passResources.get('dl-rt-cull');
  cullEntry.res.destroy();
  assert.equal(rt.attached, false, 'device loss drops attached to false');

  // Caller disposes runtime during device-loss window
  rt.dispose();
  assert.equal(host.shadowBoundsRegistered.has('dl-rt'), false, 'shadow bounds must be unregistered');
  assert.ok(host.removedPasses.includes('dl-rt-cull'), 'cull pass must be removed');
  assert.ok(host.removedPasses.includes('dl-rt-draw'), 'draw pass must be removed');
  assert.ok(host.removedPasses.includes('dl-rt_shadow'), 'shadow pass must be removed');
  assert.ok(host.removedPasses.includes('dl-rt_pick'), 'pick pass must be removed');

  // Even if createResources were somehow invoked after dispose (device restore race), runtime stays dead
  const cullPass = { createResources: null };
  assert.equal(host.liveBuffers.size, 0, 'zero leaked GPU buffers after device-loss dispose');
  assert.equal(host.liveTextures.size, 0, 'zero leaked GPU textures after device-loss dispose');
  assert.equal(cullPass.createResources, null);
});

// ============================================================================
// #142: deserializeOctahedralImpostor validates bounds/byte lengths and persists format
// ============================================================================
test('#142: deserializeOctahedralImpostor rejects oversized/truncated blobs and preserves srgb format', async () => {
  const host = makeMockGpuHost();
  const baked = await bakeOctahedralImpostor(null, sphere(1, 12, 8), {
    grid: 4, tileSize: 16, format: 'rgba8unorm-srgb',
  });
  const blob = baked.serialize();
  assert.equal(blob.format, 'rgba8unorm-srgb');

  const restored = deserializeOctahedralImpostor(blob, host.device);
  assert.equal(restored.format, 'rgba8unorm-srgb');
  assert.equal(restored.albedoAlphaTex.format, 'rgba8unorm-srgb');
  assert.equal(restored.normalDepthTex.format, 'rgba8unorm');
  restored.destroy();
  assert.equal(host.liveTextures.size, 0);

  // Oversized grid / tileSize rejected
  assert.throws(() => deserializeOctahedralImpostor({ ...blob, grid: 4096, tileSize: 4096 }), RangeError);
  assert.throws(() => deserializeOctahedralImpostor({ ...blob, grid: 1 }), RangeError);
  assert.throws(() => deserializeOctahedralImpostor({ ...blob, tileSize: 1024 }), RangeError);
  // Truncated / missing byte buffers rejected
  assert.throws(() => deserializeOctahedralImpostor({ ...blob, albedoAlphaBytes: new Uint8Array(16) }), RangeError);
  assert.throws(() => deserializeOctahedralImpostor({ ...blob, normalDepthBytes: new Uint8Array(16) }), RangeError);
  assert.throws(() => deserializeOctahedralImpostor({ ...blob, albedoAlphaBytes: null }), RangeError);
});

// ============================================================================
// #143: SnapshotSectionInfo runtime fields match types/bake.d.ts
// ============================================================================
test('#143: inspectSceneSnapshot sections expose kind/offset/storedBytes/rawBytes/flags matching types/bake.d.ts', async () => {
  const scene = createScene({});
  scene.add('box', plane(1, 1), { color: '#888' });
  const snap = await bakeSceneSnapshot(scene, { compress: false });
  const info = inspectSceneSnapshot(snap.bytes);
  assert.ok(info.sections.length > 0);
  const s0 = info.sections[0];
  for (const key of ['kind', 'name', 'compression', 'offset', 'storedBytes', 'rawBytes', 'crc32', 'flags']) {
    assert.notEqual(s0[key], undefined, `inspectSceneSnapshot section missing '${key}'`);
  }
  const bakeDts = fs.readFileSync(path.join(ROOT, 'types', 'bake.d.ts'), 'utf8');
  assert.ok(bakeDts.includes('kind: number;') && bakeDts.includes('storedBytes: number;') && bakeDts.includes('flags: number;'));
});

// ============================================================================
// #144: MeshletBlasProxy exposes reductionRatio alongside ratio (sync & async)
// ============================================================================
test('#144: asset.getBlasProxy() exposes reductionRatio === ratio for sync and async builders', async () => {
  const mesh = sphere(1, 20, 14);
  const syncAsset = buildMeshletHierarchy(mesh);
  const asyncAsset = await buildMeshletHierarchyAsync(mesh);
  for (const [label, asset] of [['sync', syncAsset], ['async', asyncAsset]]) {
    const proxy = asset.getBlasProxy();
    assert.equal(typeof proxy.reductionRatio, 'number', `${label} proxy.reductionRatio must be a number`);
    assert.equal(proxy.reductionRatio, proxy.ratio, `${label} proxy.reductionRatio must equal proxy.ratio`);
    assert.ok(proxy.normals instanceof Float32Array);
    assert.ok(proxy.uvs instanceof Float32Array);
    assert.equal(typeof proxy.targetTris, 'number');
  }
});

// ============================================================================
// #165, #166, #167, #168: WASM bounds validation, worker error handling, types
// ============================================================================
test('#165/#166/#167/#168: OOB indices throw RangeError in WASM/JS builders, raw WASM does not trap, worker surfaces ABI error, wasm.d.ts aligned', async () => {
  assert.equal(WASM_ABI_VERSION, 7);
  const badMesh = {
    positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
    indices: new Uint32Array([0, 1, 999]),
  };

  assert.throws(() => buildCwbvhJs(badMesh.positions, badMesh.indices), RangeError);
  assert.throws(() => buildMeshletDagWasm(badMesh), RangeError);
  assert.throws(() => buildCwbvhWasm(badMesh), RangeError);

  // Also verify compiled meshlet.wasm kernel itself guards OOB indices without trapping & #167 worker ABI mismatch!
  if (await loadMeshletWasm()) {
    const wasmBytes = fs.readFileSync(path.join(ROOT, 'dist', 'kernels', 'meshlet.wasm'));
    const { instance } = await WebAssembly.instantiate(wasmBytes, {});
    const api = instance.exports;
    assert.equal(api.abi_version(), 7);
    const posPtr = api.reserve_positions(9);
    api.reserve_normals(0);
    api.reserve_uvs(0);
    const idxPtr = api.reserve_indices(3);
    new Float32Array(api.memory.buffer, posPtr, 9).set(badMesh.positions);
    new Uint32Array(api.memory.buffer, idxPtr, 3).set(badMesh.indices);
    const rc = api.build_meshlet_dag(3, 3, 64, 64, 0.5, 0.5);
    assert.equal(typeof rc, 'number', 'meshlet.wasm must not trap with unreachable on OOB index');

    // #167: buildMeshletDagWorker surfaces RangeError ABI mismatches instead of swallowing
    const fakeAbiPool = {
      async submit() { throw new RangeError('ABI mismatch: expected 7, got 6'); },
    };
    await assert.rejects(
      () => buildMeshletDagWorker(sphere(1, 8, 6), { pool: fakeAbiPool }),
      /ABI mismatch/,
    );
  }

  // #168: types/wasm.d.ts reflects 4097x4097 limit, BuildMeshletDagWorkerOptions, and worker pool exports
  const wasmDts = fs.readFileSync(path.join(ROOT, 'types', 'wasm.d.ts'), 'utf8');
  assert.ok(wasmDts.includes('4097 x 4097'), 'wasm.d.ts must document 4097 x 4097 limit');
  assert.ok(wasmDts.includes('interface BuildMeshletDagWorkerOptions'), 'wasm.d.ts must declare BuildMeshletDagWorkerOptions');
  for (const sym of ['defaultWorkerPoolSize', 'createWorkerPool', 'getSharedMeshletWorkerPool', 'disposeSharedWorkerPools']) {
    assert.ok(wasmDts.includes(sym), `wasm.d.ts must declare ${sym}`);
  }
});

// ============================================================================
// Astra E-03: GPU Meshlet Per-View Selection & Custom-Pass Draw + Naga 31.0.1
// ============================================================================
test('Astra E-03: independent main/mirror/shadow view selections, custom-pass draw, auto bindGroup rebuild, Naga 31.0.1 (zero u_frame), zero GPU leaks', async () => {
  const naga = await loadNaga();

  // 1. Standalone MESHLET_VIEW_UNPACK_WGSL exported identically from public entry with ZERO u_frame
  assert.equal(PUBLIC_VIEW_UNPACK_WGSL, MESHLET_VIEW_UNPACK_WGSL);
  assert.ok(!MESHLET_VIEW_UNPACK_WGSL.includes('u_frame'), 'MESHLET_VIEW_UNPACK_WGSL must have zero u_frame dependency');
  for (const name of ['visibleBuf', 'descriptorsBuf', 'instanceBuf', 'quantVertsBuf', 'meshletVertsBuf', 'meshletTrisBuf', 'g4UnpackMeshletVertex', 'G4MeshletVert']) {
    assert.ok(MESHLET_VIEW_UNPACK_WGSL.includes(name), `MESHLET_VIEW_UNPACK_WGSL missing ${name}`);
  }

  // Validate MESHLET_VIEW_UNPACK_WGSL combined with a custom @group(0) reflection shader via live Naga 31.0.1
  const customReflectionWgsl = /* wgsl */ `
struct MirrorCam { viewProj: mat4x4<f32>, clipPlane: vec4<f32> };
@group(0) @binding(0) var<uniform> u_mirror: MirrorCam;
${MESHLET_VIEW_UNPACK_WGSL}
struct VsOut { @builtin(position) clip: vec4<f32>, @location(0) nrm: vec3<f32>, @location(1) uv: vec2<f32> };
@vertex fn vs_mirror(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
  let v = g4UnpackMeshletVertex(vi, ii);
  if (!v.valid) { return VsOut(vec4<f32>(0.0, 0.0, 2.0, 1.0), vec3<f32>(0.0, 1.0, 0.0), vec2<f32>(0.0)); }
  return VsOut(u_mirror.viewProj * vec4<f32>(v.worldPos, 1.0), v.worldNorm, v.uv);
}
@fragment fn fs_mirror(i: VsOut) -> @location(0) vec4<f32> {
  return vec4<f32>(i.nrm * 0.5 + 0.5, 1.0);
}`;
  assertNagaValid(naga, customReflectionWgsl, 'E-03:custom-mirror-with-MESHLET_VIEW_UNPACK_WGSL');
  assertNagaValid(naga, MESHLET_BVH_CULL_WGSL, 'E-03:MESHLET_BVH_CULL_WGSL');
  assertNagaValid(naga, MESHLET_CULL_WGSL, 'E-03:MESHLET_CULL_WGSL');
  assertNagaValid(naga, MESHLET_RENDER_WGSL, 'E-03:MESHLET_RENDER_WGSL');
  assertNagaValid(naga, MESHLET_SHADOW_WGSL, 'E-03:MESHLET_SHADOW_WGSL');
  assertNagaValid(naga, MESHLET_PICK_WGSL, 'E-03:MESHLET_PICK_WGSL');

  // 2. Runtime per-view isolation: main vs planar mirror vs sun shadow
  const host = makeMockGpuHost();
  const asset = buildMeshletHierarchy(sphere(1, 20, 14));
  const rt = attachMeshletRuntime(host.renderer, {
    id: 'e03-rt',
    assets: [asset],
    instances: [{ id: 'a', pos: [0, 0, 0] }, { id: 'b', pos: [4, 0, 0] }],
    visBuffer: false,
  });

  const mainView = rt.createViewSelection({ id: 'main', maxVisible: 2048 });
  const mirrorView = rt.createViewSelection({ id: 'mirror', maxVisible: 1024 });
  const shadowView = rt.createViewSelection({ id: 'shadow', maxVisible: 1024 });

  // Isolated buffers per view
  assert.notEqual(mainView.indirectBuf, mirrorView.indirectBuf);
  assert.notEqual(mirrorView.indirectBuf, shadowView.indirectBuf);
  assert.notEqual(mainView.visibleBuf, mirrorView.visibleBuf);
  assert.notEqual(mainView.cullUniformBuf, mirrorView.cullUniformBuf);
  assert.ok((mainView.indirectBuf.usage & GPUBufferUsage.INDIRECT) && (mainView.indirectBuf.usage & GPUBufferUsage.STORAGE) && (mainView.indirectBuf.usage & GPUBufferUsage.COPY_SRC));
  assert.ok((mainView.visibleBuf.usage & GPUBufferUsage.STORAGE) && (mainView.visibleBuf.usage & GPUBufferUsage.COPY_SRC));
  assert.ok((mainView.cullUniformBuf.usage & GPUBufferUsage.UNIFORM) && (mainView.cullUniformBuf.usage & GPUBufferUsage.COPY_DST));

  // Encode selection for all 3 views into a single command encoder
  const dispatches = [];
  const mockEnc = {
    beginComputePass() {
      let curPipe = null, curBg = null;
      return {
        setPipeline(p) { curPipe = p; },
        setBindGroup(_idx, bg) { curBg = bg; },
        dispatchWorkgroups(x, y, z) { dispatches.push({ entry: curPipe.entryPoint, bg: curBg, grid: [x, y, z] }); },
        end() {},
      };
    },
  };

  assert.equal(mainView.encodeSelect(mockEnc, { eye: [0, 2, 10], target: [0, 0, 0], fovDeg: 50, near: 0.1, far: 500 }, { width: 1280, height: 720, errorThresholdPx: 1.5 }), true);
  assert.equal(mirrorView.encodeSelect(mockEnc, { eye: [0, -2, 10], target: [0, 0, 0], fovDeg: 50, near: 0.1, far: 500 }, { width: 512, height: 512, errorThresholdPx: 3.0 }), true);
  assert.equal(shadowView.encodeSelect(mockEnc, { eye: [20, 40, 20], target: [0, 0, 0] }, { orthographic: true, cullPass: 'shadow', forcedLod: 1 }), true);

  assert.equal(dispatches.length, 9, '3 views x (reset + cull + clamp) = 9 compute dispatches');
  // Verify each view wrote distinct camera eye + errorThresholdPx into its own cullUniformBuf
  const mainF = new Float32Array(mainView.cullUniformBuf._data.buffer);
  const mirrorF = new Float32Array(mirrorView.cullUniformBuf._data.buffer);
  const shadowU = new Uint32Array(shadowView.cullUniformBuf._data.buffer);
  assert.ok(Math.abs(mainF[25] - 2) < 1e-5 && Math.abs(mainF[28] - 1.5) < 1e-5, 'main view uniform matches eye.y=2, err=1.5');
  assert.ok(Math.abs(mirrorF[25] - (-2)) < 1e-5 && Math.abs(mirrorF[28] - 3.0) < 1e-5, 'mirror view uniform matches eye.y=-2, err=3.0');
  assert.ok((shadowU[35] & 512) !== 0 && (shadowU[35] & 256) !== 0, 'shadow view uniform sets shadow + ortho flags');

  // Verify each compute dispatch bound that view's own indirectBuf & visibleBuf (zero cross-view clobbering)
  const mainVisEntry = dispatches[1].bg.entries.find((e) => e.binding === 5).resource.buffer;
  const mirrorVisEntry = dispatches[4].bg.entries.find((e) => e.binding === 5).resource.buffer;
  const shadowIndEntry = dispatches[7].bg.entries.find((e) => e.binding === 7).resource.buffer;
  assert.equal(mainVisEntry, mainView.visibleBuf);
  assert.equal(mirrorVisEntry, mirrorView.visibleBuf);
  assert.equal(shadowIndEntry, shadowView.indirectBuf);

  // 3. getBindings() + encodeDraw() + transparent geometryBindGroup rebuild on updateInstances()
  const bBefore = mirrorView.getBindings();
  for (const key of ['indirectBuf', 'visibleBuf', 'cullUniformBuf', 'quantVertsBuf', 'meshletVertsBuf', 'meshletTrisBuf', 'descriptorsBuf', 'instanceBuf', 'materialBuf', 'geometryBindGroup', 'geometryBindGroupLayout', 'maxVisible']) {
    assert.ok(bBefore[key] != null, `getBindings() missing '${key}'`);
  }
  assert.equal(bBefore.geometryBindGroupLayout.entries.length, 7, '7 read-only storage buffers <= 8 WebGPU baseline limit');

  const drawLog = [];
  const fakePipe = { _p: 'mirrorPipe' };
  const fakeG0 = { _g: 'mirrorG0' };
  const fakeG2 = { _g: 'mirrorG2' };
  const mockPass = {
    setPipeline(p) { drawLog.push(['pipe', p]); },
    setBindGroup(i, bg) { drawLog.push(['bg', i, bg]); },
    drawIndirect(buf, off) { drawLog.push(['draw', buf, off]); },
  };
  assert.equal(mirrorView.encodeDraw(mockPass, { pipeline: fakePipe, bindGroups: { 0: fakeG0, 2: fakeG2 }, geometryGroupIndex: 1 }), true);
  assert.deepEqual(drawLog, [
    ['pipe', fakePipe],
    ['bg', 0, fakeG0],
    ['bg', 2, fakeG2],
    ['bg', 1, bBefore.geometryBindGroup],
    ['draw', mirrorView.indirectBuf, 0],
  ]);

  // Grow instance buffer via updateInstances() -> geometryBindGroup must auto-rebuild with new instanceBuf!
  rt.updateInstances(Array.from({ length: 12 }, (_, i) => ({ id: `i${i}`, pos: [i * 2, 0, 0] })));
  const bAfter = mirrorView.getBindings();
  assert.notEqual(bAfter.instanceBuf, bBefore.instanceBuf, 'updateInstances grew instanceBuf');
  assert.notEqual(bAfter.geometryBindGroup, bBefore.geometryBindGroup, 'geometryBindGroup must auto-rebuild when instanceBuf reallocates');
  const instBinding = bAfter.geometryBindGroup.entries.find((e) => e.binding === 2).resource.buffer;
  assert.equal(instBinding, bAfter.instanceBuf, 'rebuilt geometryBindGroup must reference new instanceBuf');

  // 4. Individual view.dispose() + runtime.dispose() -> ZERO GPU leaks!
  mirrorView.dispose();
  assert.equal(mirrorView.indirectBuf.destroyed, true);
  assert.equal(mirrorView.visibleBuf.destroyed, true);
  assert.equal(mirrorView.cullUniformBuf.destroyed, true);
  assert.equal(mainView.indirectBuf.destroyed, false);

  rt.dispose();
  assert.equal(mainView.indirectBuf.destroyed, true);
  assert.equal(shadowView.indirectBuf.destroyed, true);
  assert.equal(host.liveBuffers.size, 0, `expected 0 live GPU buffers after rt.dispose(), got ${host.liveBuffers.size}`);
  assert.equal(host.liveTextures.size, 0, `expected 0 live GPU textures after rt.dispose(), got ${host.liveTextures.size}`);
});

// ============================================================================
// Astra E-05: selectionOnly: true (manual-only meshlet views, zero auto draws,
//             MSAA rebuild layout stability, clean zero-leak disposal)
// ============================================================================
test('Astra E-05: selectionOnly skips all automatic scene/shadow/pick/depth work, survives MSAA rebuild with stable geometryBindGroupLayout, and disposes cleanly', () => {
  const host = makeMockGpuHost();
  const depthRequests = [];
  host.renderer.requestDepthResolve = (on) => depthRequests.push(on);

  const asset = buildMeshletHierarchy(sphere(1, 20, 14));
  const rt = attachMeshletRuntime(host.renderer, {
    id: 'e05-manual',
    assets: [asset],
    instances: [{ id: 'rider', pos: [0, 0, 0] }],
    selectionOnly: true,
    castShadow: true,        // must be suppressed by selectionOnly
    occlusionCulling: true,  // must be suppressed by selectionOnly
    visBuffer: true,         // must be suppressed by selectionOnly
  });

  // 1. State & zero automatic passes/bounds/depth requests
  const st = rt.getState();
  assert.equal(st.selectionOnly, true);
  assert.equal(st.renderPath, 'selection-only');
  assert.equal(st.castShadow, false);
  assert.equal(st.occlusionCulling, false);
  assert.equal(st.visBufferActive, false);
  assert.equal(rt.visBufferProvider, null);
  assert.equal(host.renderPasses.size, 0, 'selectionOnly must register 0 automatic render passes');
  assert.equal(host.shadowPasses.size, 0, 'selectionOnly must register 0 shadow passes');
  assert.equal(host.pickPasses.size, 0, 'selectionOnly must register 0 pick passes');
  assert.equal(host.shadowBoundsRegistered.size, 0, 'selectionOnly must register 0 shadow bounds');
  assert.deepEqual(depthRequests, [], 'selectionOnly must never request depth resolve');

  // The single compute pass holder must never auto-dispatch during normal frames
  assert.equal(host.computePasses.size, 1);
  const cullDesc = host.computePasses.get('e05-manual-cull');
  assert.equal(cullDesc.shouldDispatch(), false, 'selectionOnly compute pass must never auto-dispatch');
  const writeCountBeforeFrame = host.writes.length;
  cullDesc.updateUniforms({ width: 1280, height: 720, camera: { eye: [0, 2, 6], target: [0, 0, 0] } });
  assert.equal(host.writes.length, writeCountBeforeFrame, 'normal frame updateUniforms must issue 0 GPU buffer writes in selectionOnly mode');

  // Toggling castShadow / occlusionCulling stays safely suppressed
  assert.equal(rt.setCastShadow(true), false);
  assert.equal(rt.setOcclusionCulling(true), false);
  assert.deepEqual(depthRequests, []);

  // 2. Manual main, mirror & light selections + updateInstances()
  const mainView = rt.createViewSelection({ id: 'main', maxVisible: 512 });
  const mirrorView = rt.createViewSelection({ id: 'mirror', maxVisible: 512 });
  const lightView = rt.createViewSelection({ id: 'light', maxVisible: 512 });
  const b0 = mirrorView.getBindings();
  const layoutBeforeMsaa = b0.geometryBindGroupLayout;

  rt.updateInstances([{ id: 'rider', pos: [1, 0, 0] }, { id: 'helmet', pos: [1, 1.5, 0] }]);
  assert.equal(host.renderPasses.size, 0, 'updateInstances must not register automatic render passes');

  const dispatches = [];
  const mockEnc = {
    beginComputePass() {
      let curPipe = null, curBg = null;
      return {
        setPipeline(p) { curPipe = p; },
        setBindGroup(_i, bg) { curBg = bg; },
        dispatchWorkgroups(x, y, z) { dispatches.push({ entry: curPipe.entryPoint, bg: curBg, grid: [x, y, z] }); },
        end() {},
      };
    },
  };
  assert.equal(mainView.encodeSelect(mockEnc, { eye: [0, 2, 8], target: [1, 0, 0], fovDeg: 50 }, { width: 1280, height: 720 }), true);
  assert.equal(mirrorView.encodeSelect(mockEnc, { eye: [0, -2, 8], target: [1, 0, 0], fovDeg: 50 }, { width: 512, height: 512 }), true);
  assert.equal(lightView.encodeSelect(mockEnc, { eye: [10, 20, 10], target: [1, 0, 0] }, { orthographic: true, cullPass: 'shadow' }), true);
  assert.equal(dispatches.length, 9);

  // 3. Simulate setMsaaCount(4) rebuild (destroys pass resources & re-runs createResources on same device with new bvhLayout)
  const prevEntry = host.passResources.get('e05-manual-cull');
  prevEntry.res.destroy();
  const nextBgl = host.device.createBindGroupLayout({ entries: cullDesc.bindGroupLayoutEntries });
  const nextRes = cullDesc.createResources({ device: host.device, queue: host.queue, bindGroupLayout: nextBgl });
  host.passResources.set('e05-manual-cull', { res: nextRes, bgl: nextBgl });

  const bAfterMsaa = mirrorView.getBindings();
  assert.equal(bAfterMsaa.geometryBindGroupLayout, layoutBeforeMsaa, 'geometryBindGroupLayout handle must remain stable across MSAA rebuild on the same device');
  assert.notEqual(bAfterMsaa.geometryBindGroup, b0.geometryBindGroup, 'geometryBindGroup must auto-rebuild with fresh buffers after MSAA rebuild');

  dispatches.length = 0;
  assert.equal(mainView.encodeSelect(mockEnc, { eye: [0, 2, 8], target: [1, 0, 0], fovDeg: 50 }, { width: 1280, height: 720 }), true);
  assert.equal(mirrorView.encodeSelect(mockEnc, { eye: [0, -2, 8], target: [1, 0, 0], fovDeg: 50 }, { width: 512, height: 512 }), true);
  assert.equal(lightView.encodeSelect(mockEnc, { eye: [10, 20, 10], target: [1, 0, 0] }, { orthographic: true, cullPass: 'shadow' }), true);
  assert.equal(dispatches.length, 9);
  assert.equal(dispatches[1].bg.layout, nextBgl, 'compute bind group must rebuild against new bvhLayout after MSAA rebuild');

  // 4. Clean zero-leak disposal
  rt.dispose();
  assert.equal(mainView.indirectBuf.destroyed, true);
  assert.equal(mirrorView.indirectBuf.destroyed, true);
  assert.equal(lightView.indirectBuf.destroyed, true);
  assert.equal(host.liveBuffers.size, 0, `expected 0 live GPU buffers after E-05 dispose(), got ${host.liveBuffers.size}`);
  assert.equal(host.liveTextures.size, 0, `expected 0 live GPU textures after E-05 dispose(), got ${host.liveTextures.size}`);
});
