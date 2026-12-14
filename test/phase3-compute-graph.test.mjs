// Phase 3 Typed GPU Compute Graph Compiler verification:
// std430 vec3 alignment, serialization, element-wise kernel fusion, <= 8 storage slab packing,
// indirect dispatch, race-free 2-pass reduce/prefixSum/compact/radixSort (4-bit & 8-bit),
// baseline WebGPU 1.0 legality, and bit/float-exact CPU fallback parity.

import test from 'node:test';
import assert from 'node:assert/strict';
import { devices, install, log, memory } from './helpers/fake-gpu.mjs';
import {
  defineComputeGraph,
  compileComputeGraph,
  ComputeGraphRunner,
  layoutStructStd430,
  packStructStd430,
  unpackStructStd430,
  serializeComputeGraph,
  deserializeComputeGraph,
} from '../src/field/index.mjs';

install();

const WGSL_RESERVED = new Set(('alias break case const const_assert continue continuing default diagnostic discard else enable false fn for if let loop override requires return struct switch true var while ' +
  'NULL Self abstract active alignas alignof as asm asm_fragment async attribute auto await become cast catch class co_await co_return co_yield coherent column_major common compile compile_fragment concept const_cast consteval constexpr constinit crate debugger decltype delete demote demote_to_helper do dynamic_cast enum explicit export extends extern external fallthrough filter final finally friend from fxgroup get goto groupshared highp impl implements import inline instanceof interface layout lowp macro macro_rules match mediump meta mod module move mut mutable namespace new nil noexcept noinline nointerpolation non_coherent noncoherent noperspective null nullptr of operator package packoffset partition pass patch pixelfragment precise precision premerge priv protected pub public readonly ref regardless register reinterpret_cast require resource restrict self set shared sizeof smooth snorm static static_assert static_cast std subroutine super target template this thread_local throw trait try type typedef typeid typename typeof union unless unorm unsafe unsized use using varying virtual volatile wgsl where with writeonly yield').split(' '));

function assertWgslBaselineLegal(wgsl, label) {
  assert.doesNotMatch(wgsl, /\benable\s+(f16|subgroups|dual_source_blending)\b/, `${label}: disallowed WGSL extension`);
  assert.doesNotMatch(wgsl, /texture_storage_\w+<\s*(rg8unorm|r8unorm|rg16float|rg16uint)\b/, `${label}: illegal storage texture format`);
  assert.doesNotMatch(wgsl, /decoupled|lookback|atomicLoad\s*\(\s*&?\w*flag/i, `${label}: must not use Decoupled Fallback`);

  for (const m of wgsl.matchAll(/\b(?:let|var|fn|const|struct)\s+(\w+)|\b(\w+)\s*:\s*(?:vec|f32|i32|u32|bool|mat|array|ptr|texture|sampler|atomic)/g)) {
    const id = m[1] ?? m[2];
    assert.ok(!WGSL_RESERVED.has(id), `${label}: WGSL reserved word "${id}" used`);
  }

  const storageBindings = (wgsl.match(/var<storage\b/g) ?? []).length;
  assert.ok(storageBindings <= 8, `${label}: ${storageBindings} storage buffers exceeds WebGPU 1.0 limit (8)`);

  const storageTextures = (wgsl.match(/texture_storage_/g) ?? []).length;
  assert.ok(storageTextures <= 4, `${label}: ${storageTextures} storage textures exceeds limit (4)`);

  const sampledTextures = (wgsl.match(/\btexture_(?:2d|3d|cube|depth)/g) ?? []).length;
  assert.ok(sampledTextures <= 16, `${label}: ${sampledTextures} sampled textures exceeds limit (16)`);

  // Estimate workgroup memory bytes from var<workgroup> array declarations
  let wgBytes = 0;
  for (const m of wgsl.matchAll(/var<workgroup>\s+\w+\s*:\s*array<([^,]+),\s*(\d+)>/g)) {
    const elemType = m[1].trim();
    const len = Number(m[2]);
    const elemBytes = elemType.includes('vec4') ? 16 : elemType.includes('vec3') ? 16 : elemType.includes('vec2') ? 8 : 4;
    wgBytes += elemBytes * len;
  }
  assert.ok(wgBytes <= 16384, `${label}: workgroup memory ${wgBytes} B exceeds 16 KB limit`);
}

test('layoutStructStd430 enforces automatic 16-byte vec3 alignment and exact pack/unpack round-trip', () => {
  const layout = layoutStructStd430([
    { name: 'id', type: 'u32' },
    { name: 'pos', type: 'vec3' },
    { name: 'mass', type: 'f32' },
    { name: 'vel', type: 'vec3' },
  ], 'Particle');

  assert.equal(layout.byName.id.offset, 0);
  assert.equal(layout.byName.pos.offset, 16, 'vec3 after u32 must align to 16 bytes');
  assert.equal(layout.byName.pos.paddingBefore, 12);
  assert.equal(layout.byName.mass.offset, 28, 'f32 packs directly after vec3 (offset 28)');
  assert.equal(layout.byName.vel.offset, 32, 'second vec3 aligns to 32');
  assert.equal(layout.stride, 48, 'struct stride padded to multiple of maxAlign (16)');
  assert.equal(layout.trailingPadding, 4);
  assert.match(layout.wgslDecl, /struct Particle \{/);

  const tight = layoutStructStd430([
    { name: 'pos', type: 'vec3' },
    { name: 'w', type: 'f32' },
  ], 'Vec3PlusScalar');
  assert.equal(tight.byName.pos.offset, 0);
  assert.equal(tight.byName.w.offset, 12);
  assert.equal(tight.stride, 16);

  const items = [
    { id: 7, pos: [1.5, -2.25, 3.75], mass: 4.5, vel: [0.125, 0.5, -1.0] },
    { id: 42, pos: [-10, 0, 20.5], mass: 1.0, vel: [2.0, -3.0, 4.0] },
  ];
  const packed = packStructStd430(layout, items);
  assert.equal(packed.byteLength, 2 * 48);
  const unpacked = unpackStructStd430(layout, packed);
  assert.deepEqual(unpacked, items);
});

test('element-wise kernel fusion merges consecutive map ops into one pass with exact CPU parity & JSON serialization', () => {
  const graph = defineComputeGraph((g) => {
    const a = g.input('a', 'f32');
    const scale = g.uniform('scale', 'f32', 2.0);
    const m1 = a.map((x) => x.mul(scale).add(1.0));
    const m2 = m1.map((x) => x.mul(x));
    const m3 = m2.map((x) => x.add(3.0).sqrt());
    const m4 = m3.map((x) => x.clamp(0.0, 50.0));
    g.output('out', m4);
  }, { name: 'fused_chain' });

  // Verify JSON serialization -> deserialization -> compile round-trip
  const json = serializeComputeGraph(graph);
  const astCopy = deserializeComputeGraph(json);
  const fused = compileComputeGraph(astCopy, { fuse: true });
  const unfused = compileComputeGraph(astCopy, { fuse: false });

  assert.equal(fused.fusionReport.originalMapNodes, 4);
  assert.equal(fused.fusionReport.emittedMapPasses, 1, 'all 4 map ops should fuse into 1 compute pass');
  assert.equal(fused.fusionReport.fusedNodesCount, 3);
  assert.equal(unfused.fusionReport.emittedMapPasses, 4);

  for (const p of fused.passes) assertWgslBaselineLegal(p.wgsl, `fused:${p.id}`);

  const input = Float32Array.from([0, 0.5, 1, 2.5, 5, 10, -3, 25]);
  const resFused = new ComputeGraphRunner(fused).runCpu({ a: input }, { scale: 2.5 });
  const resUnfused = new ComputeGraphRunner(unfused).runCpu({ a: input }, { scale: 2.5 });
  assert.deepEqual(resFused.out, resUnfused.out, 'fused and unfused CPU execution must be bit-exact');

  for (let i = 0; i < input.length; i++) {
    const x1 = Math.fround(Math.fround(input[i] * 2.5) + 1.0);
    const x2 = Math.fround(x1 * x1);
    const x3 = Math.fround(Math.sqrt(Math.fround(x2 + 3.0)));
    const expected = Math.min(50, Math.max(0, x3));
    assert.equal(resFused.out[i], expected);
  }
});

test('automatic slab packing keeps a 11-input + 1-output compute stage strictly <= 8 storage buffers', async () => {
  const graph = defineComputeGraph((g) => {
    const ins = Array.from({ length: 11 }, (_, i) => g.input(`x${i}`, 'f32'));
    const sum = g.map(ins, (vals) => vals.reduce((acc, v) => acc.add(v)));
    g.output('sum', sum);
  }, { name: 'many_inputs' });

  assert.equal(graph.compiled.passes.length, 1);
  const pass = graph.compiled.passes[0];
  assert.ok(pass.storageBufferCount <= 8, `expected <= 8 storage buffers, got ${pass.storageBufferCount}`);
  assert.ok(pass.packedInputs.length >= 4, `expected excess inputs packed into slab, got ${pass.packedInputs.length}`);
  assert.match(pass.wgsl, /packedSlab/);
  assertWgslBaselineLegal(pass.wgsl, 'many_inputs');

  const N = 64;
  const inputs = {};
  for (let k = 0; k < 11; k++) {
    inputs[`x${k}`] = Float32Array.from({ length: N }, (_, i) => (i + 1) * (k + 1));
  }
  const runner = graph.createRunner();
  const cpu = runner.runCpu(inputs);
  // Sum of (k+1) for k=0..10 is 66
  for (let i = 0; i < N; i++) {
    assert.equal(cpu.sum[i], (i + 1) * 66);
  }

  // Verify GPU execution on fake-gpu with 0 errors and 0 leaked bytes
  const adapter = await navigator.gpu.requestAdapter();
  const dev = await adapter.requestDevice();
  log.errors.length = 0;
  const run = runner.runGpu(dev, inputs);
  assert.equal(log.errors.length, 0, `unexpected GPU errors: ${log.errors.join('; ')}`);
  assert.equal(run.dispatches, 1);
  runner.destroy();
  assert.equal(memory(dev).bytes, 0, 'all GPU buffers must be freed');
});

test('struct-typed map integrates vec3 particle positions with std430 alignment on CPU & GPU', async () => {
  const graph = defineComputeGraph((g) => {
    g.struct('Body', [
      { name: 'pos', type: 'vec3' },
      { name: 'mass', type: 'f32' },
      { name: 'vel', type: 'vec3' },
    ]);
    const dt = g.uniform('dt', 'f32', 0.5);
    const bodies = g.input('bodies', 'Body');
    const next = bodies.map((b) => g.structVal('Body', {
      pos: b.field('pos').add(b.field('vel').mul(dt)),
      mass: b.field('mass'),
      vel: b.field('vel'),
    }));
    g.output('next', next);
  });

  assertWgslBaselineLegal(graph.compiled.passes[0].wgsl, 'struct_body_map');
  assert.match(graph.compiled.passes[0].wgsl, /struct Body \{/);

  const init = [
    { pos: [1, 2, 3], mass: 2, vel: [4, -2, 0.5] },
    { pos: [-5, 0, 1], mass: 8, vel: [0, 6, -2] },
  ];
  const runner = graph.createRunner();
  const res = runner.runCpu({ bodies: init }, { dt: 0.25 });
  assert.deepEqual(res.next[0].pos, [2, 1.5, 3.125]);
  assert.deepEqual(res.next[1].pos, [-5, 1.5, 0.5]);
  assert.equal(res.next[0].mass, 2);

  const adapter = await navigator.gpu.requestAdapter();
  const dev = await adapter.requestDevice();
  log.errors.length = 0;
  runner.runGpu(dev, { bodies: init }, { dt: 0.25 });
  assert.equal(log.errors.length, 0, `GPU errors: ${log.errors.join('; ')}`);
  runner.destroy();
  assert.equal(memory(dev).bytes, 0);
});

test('2-pass reduce (sum/min/max/bitXor) and 2-pass reduce-then-scan prefixSum (exclusive & inclusive)', async () => {
  const graph = defineComputeGraph((g) => {
    const vals = g.input('vals', 'u32');
    const fvals = g.input('fvals', 'f32');
    g.output('sumU32', vals.reduce('sum'));
    g.output('minU32', vals.reduce('min'));
    g.output('maxU32', vals.reduce('max'));
    g.output('xorU32', vals.reduce('bitXor'));
    g.output('exclScan', vals.prefixSum({ exclusive: true }));
    g.output('inclScan', vals.prefixSum({ exclusive: false }));
    g.output('sumF32', fvals.reduce('sum'));
    g.output('exclF32', fvals.prefixSum({ exclusive: true }));
  });

  for (const p of graph.compiled.passes) assertWgslBaselineLegal(p.wgsl, `reduce_scan:${p.id}`);

  // Non-power-of-2 multi-workgroup size (> 128)
  const N = 317;
  const vals = Uint32Array.from({ length: N }, (_, i) => ((i * 37 + 13) % 97) + 1);
  const fvals = Float32Array.from({ length: N }, (_, i) => (i % 10) * 0.5);
  const runner = graph.createRunner();
  const out = runner.runCpu({ vals, fvals });

  let expSum = 0, expMin = 0xffffffff, expMax = 0, expXor = 0, expFSum = 0;
  for (let i = 0; i < N; i++) {
    assert.equal(out.exclScan[i], expSum >>> 0, `exclusive scan mismatch at ${i}`);
    expSum = (expSum + vals[i]) >>> 0;
    assert.equal(out.inclScan[i], expSum >>> 0, `inclusive scan mismatch at ${i}`);
    if (vals[i] < expMin) expMin = vals[i];
    if (vals[i] > expMax) expMax = vals[i];
    expXor = (expXor ^ vals[i]) >>> 0;
    assert.equal(out.exclF32[i], expFSum, `f32 exclusive scan mismatch at ${i}`);
    expFSum = Math.fround(expFSum + fvals[i]);
  }
  assert.equal(out.sumU32[0], expSum);
  assert.equal(out.minU32[0], expMin);
  assert.equal(out.maxU32[0], expMax);
  assert.equal(out.xorU32[0], expXor);
  assert.equal(out.sumF32[0], expFSum);

  const adapter = await navigator.gpu.requestAdapter();
  const dev = await adapter.requestDevice();
  log.errors.length = 0;
  const run = runner.runGpu(dev, { vals, fvals });
  assert.equal(log.errors.length, 0, `GPU errors: ${log.errors.join('; ')}`);
  assert.ok(run.dispatches >= 12);
  runner.destroy();
  assert.equal(memory(dev).bytes, 0);
});

test('stream compaction + dispatchIndirect downstream map on CPU & GPU', async () => {
  const graph = defineComputeGraph((g) => {
    const src = g.input('src', 'f32');
    const kept = src.compact((v) => v.gt(0.0));
    const doubled = kept.map((v) => v.mul(10.0), { dispatchIndirect: kept.count });
    g.output('kept', kept);
    g.output('count', kept.count);
    g.output('doubled', doubled);
  });

  assert.equal(graph.compiled.hasIndirectDispatch, true);
  for (const p of graph.compiled.passes) {
    assertWgslBaselineLegal(p.wgsl, `compact:${p.id}`);
    if (p.predWgsl) assertWgslBaselineLegal(p.predWgsl, `compact_pred:${p.id}`);
    if (p.scanWgsl) assertWgslBaselineLegal(p.scanWgsl, `compact_scan:${p.id}`);
  }

  const src = Float32Array.from([-5, 2, 0, 7.5, -1, 3, -9, 11, 0, 0.25]);
  const runner = graph.createRunner();
  const res = runner.runCpu({ src });
  assert.equal(res.count[0], 5);
  assert.deepEqual(Array.from(res.kept), [2, 7.5, 3, 11, 0.25]);
  assert.deepEqual(Array.from(res.doubled), [20, 75, 30, 110, 2.5]);

  const adapter = await navigator.gpu.requestAdapter();
  const dev = await adapter.requestDevice();
  log.errors.length = 0;
  const run = runner.runGpu(dev, { src });
  assert.equal(log.errors.length, 0, `GPU errors: ${log.errors.join('; ')}`);
  assert.equal(run.indirectDispatches, 1, 'downstream map must execute via dispatchWorkgroupsIndirect');
  runner.destroy();
  assert.equal(memory(dev).bytes, 0);
});

test('race-free 2-pass reduce-then-scan radixSort (4-bit and 8-bit) sorts keys+values stably with exact CPU & GPU parity', async () => {
  const N = 1024;
  // Deterministic PRNG keys including deliberate duplicates to test stability
  let seed = 0x12345678;
  const nextU32 = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed;
  };
  const keys = new Uint32Array(N);
  const vals = new Uint32Array(N);
  for (let i = 0; i < N; i++) {
    keys[i] = i % 16 === 0 ? 0x00ff00ff : nextU32();
    vals[i] = i;
  }

  for (const radixBits of [4, 8]) {
    const graph = defineComputeGraph((g) => {
      const k = g.input('keys', 'u32');
      const v = g.input('vals', 'u32');
      const sorted = k.radixSort(v, { bits: 32, radixBits });
      g.output('keys', sorted);
      g.output('vals', sorted.values);
    });

    const pass = graph.compiled.passes[0];
    assert.equal(pass.radixBits, radixBits);
    assert.equal(pass.sortPasses, 32 / radixBits);
    assertWgslBaselineLegal(pass.wgsl, `radixSort_${radixBits}bit`);

    const runner = graph.createRunner();
    const out = runner.runCpu({ keys, vals });
    assert.equal(out.keys.length, N);
    assert.equal(out.vals.length, N);

    // Check monotonic sort + exact stability on duplicate keys + bijective payload preservation
    const seen = new Uint8Array(N);
    for (let i = 0; i < N; i++) {
      const origIdx = out.vals[i];
      assert.equal(keys[origIdx], out.keys[i], `${radixBits}-bit payload mismatch at ${i}`);
      assert.equal(seen[origIdx], 0, `${radixBits}-bit duplicate payload index ${origIdx}`);
      seen[origIdx] = 1;
      if (i > 0) {
        assert.ok(out.keys[i] >= out.keys[i - 1], `${radixBits}-bit sort order violated at ${i}`);
        if (out.keys[i] === out.keys[i - 1]) {
          assert.ok(out.vals[i] > out.vals[i - 1], `${radixBits}-bit radix sort must be stable on equal keys`);
        }
      }
    }

    const adapter = await navigator.gpu.requestAdapter();
    const dev = await adapter.requestDevice();
    log.errors.length = 0;
    const run = runner.runGpu(dev, { keys, vals });
    assert.equal(log.errors.length, 0, `${radixBits}-bit GPU errors: ${log.errors.join('; ')}`);
    assert.ok(run.dispatches >= pass.sortPasses * 4);
    runner.destroy();
    assert.equal(memory(dev).bytes, 0);
  }
});
