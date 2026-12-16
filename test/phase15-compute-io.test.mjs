// Wave M1-A verification:
//   G1: @gelatin/engine/compute subpath + ComputeGraphRunner.encode() single-encoder dispatch & cached bind groups
//   G2: createReadbackRing() zero-stall 3-slot MAP_READ|COPY_DST staging ring
//   G5-upload: uploadTexture() full-mip 2D/3D/Cube uncompressed HDR/LDR & BC1-BC7 block-aligned uploads

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import { install, log, memory } from './helpers/fake-gpu.mjs';
import {
  defineComputeGraph,
  ComputeGraphRunner,
  createReadbackRing,
  uploadTexture,
} from '../src/field/compute-graph.mjs';

install();

/** Minimal controllable mock GPUDevice for exact call tracing & deferred mapAsync control. */
function makeTraceDevice(features = []) {
  const buffers = [];
  const textures = [];
  const bindGroups = [];
  const writeBuffers = [];
  const writeTextures = [];
  const submits = [];
  const copies = [];
  const dispatches = [];
  const mapControls = [];

  const device = {
    features: new Set(features),
    limits: { maxTextureDimension2D: 8192, maxTextureArrayLayers: 2048 },
    createBuffer(desc) {
      const mem = new Uint8Array(desc.size);
      const buf = {
        kind: 'buffer',
        id: buffers.length + 1,
        size: desc.size,
        usage: desc.usage,
        label: desc.label,
        mem,
        destroyed: false,
        mapped: false,
        unmapCalls: 0,
        destroy() {
          this.destroyed = true;
        },
        mapAsync(mode) {
          let resolve;
          let reject;
          const promise = new Promise((res, rej) => {
            resolve = () => {
              this.mapped = true;
              res();
            };
            reject = (err) => rej(err);
          });
          mapControls.push({ buffer: this, mode, resolve, reject });
          return promise;
        },
        getMappedRange(offset = 0, size = this.size - offset) {
          if (!this.mapped) throw new Error('getMappedRange called while not mapped');
          return this.mem.buffer.slice(offset, offset + size);
        },
        unmap() {
          this.mapped = false;
          this.unmapCalls++;
        },
      };
      buffers.push(buf);
      return buf;
    },
    createTexture(desc) {
      const tex = {
        kind: 'texture',
        id: textures.length + 1,
        desc,
        destroyed: false,
        views: [],
        createView(viewDesc) {
          const view = { kind: 'view', texture: tex, viewDesc };
          tex.views.push(view);
          return view;
        },
        destroy() {
          this.destroyed = true;
        },
      };
      textures.push(tex);
      return tex;
    },
    createShaderModule(desc) { return { kind: 'shader', code: desc.code }; },
    createBindGroupLayout(desc) { return { kind: 'bgl', entries: desc.entries }; },
    createPipelineLayout(desc) { return { kind: 'pl', bindGroupLayouts: desc.bindGroupLayouts }; },
    createComputePipeline(desc) { return { kind: 'cp', desc }; },
    createBindGroup(desc) {
      const bg = { kind: 'bg', id: bindGroups.length + 1, ...desc };
      bindGroups.push(bg);
      return bg;
    },
    createCommandEncoder() {
      const ops = [];
      return {
        beginComputePass() {
          let curPipe = null;
          let curBg = null;
          return {
            setPipeline(p) { curPipe = p; },
            setBindGroup(idx, bg) { curBg = { idx, bg }; },
            dispatchWorkgroups(x, y, z) { dispatches.push({ kind: 'direct', pipe: curPipe, bg: curBg, args: [x, y, z] }); },
            dispatchWorkgroupsIndirect(buf, off) { dispatches.push({ kind: 'indirect', pipe: curPipe, bg: curBg, buf, off }); },
            end() {},
          };
        },
        copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
          copies.push({ src, srcOff, dst, dstOff, size });
          ops.push(() => {
            dst.mem.set(src.mem.subarray(srcOff, srcOff + size), dstOff);
          });
        },
        finish() { return { ops }; },
      };
    },
    queue: {
      writeBuffer(buf, offset, data, dataOff = 0, size) {
        const isView = ArrayBuffer.isView(data);
        const bytes = isView
          ? new Uint8Array(data.buffer, data.byteOffset + dataOff * (data.BYTES_PER_ELEMENT ?? 1), size !== undefined ? size * (data.BYTES_PER_ELEMENT ?? 1) : data.byteLength)
          : new Uint8Array(data, dataOff, size ?? data.byteLength);
        buf.mem.set(bytes, offset);
        writeBuffers.push({ buf, offset, byteLength: bytes.byteLength });
      },
      writeTexture(dst, data, layout, size) {
        writeTextures.push({
          texture: dst.texture,
          mipLevel: dst.mipLevel ?? 0,
          origin: dst.origin ?? [0, 0, 0],
          byteLength: data.byteLength,
          layout: { ...layout },
          size: [...size],
        });
      },
      submit(cmds) {
        submits.push(cmds);
        for (const c of cmds) for (const fn of c.ops) fn();
      },
    },
  };

  return { device, buffers, textures, bindGroups, writeBuffers, writeTextures, submits, copies, dispatches, mapControls };
}

test('G1: package.json exposes ./compute subpath pointing to compute-graph.mjs + types/compute.d.ts', async () => {
  const pkg = JSON.parse(await fs.readFile(new URL('../package.json', import.meta.url), 'utf8'));
  assert.deepEqual(pkg.exports['./compute'], {
    types: './types/compute.d.ts',
    import: './src/field/compute-graph.mjs',
    default: './src/field/compute-graph.mjs',
  });
});

test('G1: ComputeGraphRunner.encode() records onto external encoder with cached bind groups & zero queue.submit()', () => {
  const { device, buffers, bindGroups, writeBuffers, submits, dispatches } = makeTraceDevice();
  const graph = defineComputeGraph((g) => {
    const x = g.input('x', 'f32');
    const gain = g.uniform('gain', 'f32', 2.0);
    const y = x.map((v) => v.mul(gain).add(1.0));
    g.output('y', y);
  }, { name: 'encode_cached_test' });

  const runner = graph.createRunner(device);
  const extIn = device.createBuffer({ size: 64 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const extOut = device.createBuffer({ size: 64 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

  // Frame 1: allocates internal uniform buffer and 1 bind group, zero queue.submit()
  const enc1 = device.createCommandEncoder();
  const r1 = runner.encode(enc1, {
    inputs: { x: extIn },
    outputs: { y: extOut },
    count: 64,
    uniforms: { gain: 3.0 },
  });
  assert.equal(submits.length, 0, 'encode() must NEVER call queue.submit()');
  assert.equal(r1.dispatches, 1);
  assert.equal(r1.outputs.y, extOut, 'external output GPUBuffer override must be honored');
  assert.equal(r1.bindGroupCreations, 1);
  assert.equal(r1.bindGroupHits, 0);
  assert.equal(bindGroups.length, 1);
  const bufsAfterF1 = buffers.length;
  const writesAfterF1 = writeBuffers.length;

  // Frame 2: same bindings + same uniform -> 100% cached bind group, 0 buffer allocs, 0 uniform writes, 0 submits!
  const enc2 = device.createCommandEncoder();
  const r2 = runner.encode(enc2, { uniforms: { gain: 3.0 } });
  assert.equal(submits.length, 0);
  assert.equal(r2.bindGroupCreations, 0, 'Frame 2 must reuse cached bind group');
  assert.equal(r2.bindGroupHits, 1);
  assert.equal(buffers.length, bufsAfterF1, 'Frame 2 must allocate 0 new GPU buffers');
  assert.equal(writeBuffers.length, writesAfterF1, 'Unchanged uniform should skip redundant writeBuffer');

  // Frame 3: updated uniform value -> writes uniform buffer in place, STILL 0 bind group creations & 0 buffer allocs!
  const enc3 = device.createCommandEncoder();
  const r3 = runner.encode(enc3, { uniforms: { gain: 7.5 } });
  assert.equal(submits.length, 0);
  assert.equal(r3.bindGroupCreations, 0);
  assert.equal(r3.bindGroupHits, 1);
  assert.equal(buffers.length, bufsAfterF1);
  assert.equal(writeBuffers.length, writesAfterF1 + 1, 'Changed uniform must update cached uniform buffer');

  // Frame 4: swap input buffer -> cleanly invalidates and rebuilds only the changed bind group
  const extIn2 = device.createBuffer({ size: 64 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const enc4 = device.createCommandEncoder();
  const r4 = runner.encode(enc4, { inputs: { x: extIn2 }, outputs: { y: extOut }, count: 64, uniforms: { gain: 7.5 } });
  assert.equal(r4.bindGroupCreations, 1);
  assert.equal(r4.bindGroupHits, 0);
  assert.equal(dispatches.length, 4);

  // Destroy runner: frees internally owned buffers, MUST NOT destroy caller-owned external buffers!
  runner.destroy();
  assert.equal(extIn.destroyed, false, 'destroy() must not destroy external input buffer');
  assert.equal(extIn2.destroyed, false, 'destroy() must not destroy external input buffer');
  assert.equal(extOut.destroyed, false, 'destroy() must not destroy external output buffer');
  assert.throws(() => runner.encode(device.createCommandEncoder()), /destroyed/);
});

test('G1: ComputeGraphRunner.encode() handles all pass kinds (slab map, reduce, scan, compact+indirect, radixSort) on fake-gpu with 0 leaks', async () => {
  const adapter = await navigator.gpu.requestAdapter();
  const dev = await adapter.requestDevice();

  const graph = defineComputeGraph((g) => {
    const ins = Array.from({ length: 10 }, (_, i) => g.input(`x${i}`, 'f32'));
    const summed = g.map(ins, (vals) => vals.reduce((acc, v) => acc.add(v)));
    const total = summed.reduce('sum');
    const scanned = summed.prefixSum({ exclusive: true });
    const kept = summed.compact((v) => v.gt(0.0));
    const scaled = kept.map((v) => v.mul(2.0), { dispatchIndirect: kept.count });
    const keys = g.input('keys', 'u32');
    const sorted = keys.radixSort(null, { bits: 16, radixBits: 8 });
    g.output('total', total);
    g.output('scanned', scanned);
    g.output('scaled', scaled);
    g.output('sorted', sorted);
  }, { name: 'all_passes_encode' });

  const N = 160;
  const inputs = { keys: Uint32Array.from({ length: N }, (_, i) => (N - i) * 7) };
  for (let k = 0; k < 10; k++) {
    inputs[`x${k}`] = Float32Array.from({ length: N }, (_, i) => i - 20 + k);
  }

  log.errors.length = 0;
  const submitsBefore = log.submits;
  const runner = graph.createRunner(dev);

  const enc1 = dev.createCommandEncoder();
  const res1 = runner.encode(enc1, { inputs });
  assert.equal(log.submits, submitsBefore, 'encode() must not call device.queue.submit()');
  assert.equal(res1.indirectDispatches, 1);
  assert.ok(res1.dispatches >= 15);
  assert.ok(res1.bindGroupCreations > 0);
  dev.queue.submit([enc1.finish()]);

  // Second frame reuses cached inputs, scratch buffers, and 100% of bind groups
  const enc2 = dev.createCommandEncoder();
  const res2 = runner.encode(enc2, { inputs });
  assert.equal(res2.bindGroupCreations, 0, 'Steady-state frame must create 0 new bind groups across all pass kinds');
  assert.equal(res2.bindGroupHits, res1.bindGroupCreations);
  dev.queue.submit([enc2.finish()]);

  assert.equal(log.errors.length, 0, `unexpected GPU errors: ${log.errors.join('; ')}`);
  runner.dispose();
  assert.equal(memory(dev).bytes, 0, 'dispose() must free every internally owned GPU buffer');
});

test('G2: createReadbackRing() 3-slot non-blocking rotation, zero-stall when busy, latestFloat32(), out-of-order safety, and disposal', async () => {
  const { device, buffers, copies, mapControls } = makeTraceDevice();
  const byteSize = 16; // 4 floats
  const srcBuf = device.createBuffer({ size: byteSize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });

  const ring = createReadbackRing(device, byteSize, { slots: 3, label: 'buoyancy' });
  assert.equal(ring.slotCount, 3);
  assert.equal(ring.byteSize, 16);
  assert.equal(ring.alignedByteSize, 16);
  assert.equal(ring.pending, 0);
  assert.equal(ring.disposed, false);
  // 3 staging buffers created with MAP_READ | COPY_DST
  const staging = buffers.slice(1);
  assert.equal(staging.length, 3);
  for (let i = 0; i < 3; i++) {
    assert.equal(staging[i].usage, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    assert.equal(staging[i].label, `buoyancy[${i}]`);
  }

  // Initial snapshot before any completion
  const init = ring.latest();
  assert.equal(init.generation, 0);
  assert.equal(init.frame, 0);
  assert.equal(init.bytes.byteLength, 16);
  assert.deepEqual([...ring.latestFloat32()], [0, 0, 0, 0]);

  // Queue 3 frames in flight concurrently (frames 1, 2, 3) without resolving mapAsync yet
  const frameVals = [
    new Float32Array([1.25, -3.5, 42.0, 0.0625]),
    new Float32Array([2.5, 10.0, -7.25, 0.5]),
    new Float32Array([9.0, 8.0, 7.0, 6.0]),
  ];
  const pendingPromises = [];
  for (let f = 0; f < 3; f++) {
    device.queue.writeBuffer(srcBuf, 0, frameVals[f]);
    const enc = device.createCommandEncoder();
    assert.equal(ring.encodeCopy(enc, srcBuf, 0, byteSize), true, `frame ${f + 1} copy should acquire free slot`);
    device.queue.submit([enc.finish()]);
    pendingPromises.push(ring.onSubmitted());
  }
  assert.equal(ring.pending, 3);
  assert.equal(mapControls.length, 3);
  assert.equal(copies.length, 3);

  // Frame 4 while all 3 slots are busy mapping -> ZERO-STALL NO-OP (returns false, records 0 copies)
  const encBusy = device.createCommandEncoder();
  assert.equal(ring.encodeCopy(encBusy, srcBuf, 0, byteSize), false, 'must be no-op when all 3 slots are busy');
  assert.equal(copies.length, 3, 'busy ring must not record copyBufferToBuffer');

  // Resolve frame 2 BEFORE frame 1 to test out-of-order completion protection!
  mapControls[1].resolve();
  assert.equal(await pendingPromises[1], true);
  assert.equal(ring.latest().generation, 1);
  assert.equal(ring.latest().frame, 2);
  assert.deepEqual([...ring.latestFloat32()], [...frameVals[1]]);
  assert.equal(staging[1].unmapCalls, 1, 'slot must be unmapped immediately after snapshot copy');
  assert.equal(ring.pending, 2);

  // Now older frame 1 resolves -> MUST NOT overwrite newer frame 2 snapshot, but MUST unmap & free slot 0!
  mapControls[0].resolve();
  assert.equal(await pendingPromises[0], false);
  assert.equal(ring.latest().generation, 1, 'stale frame must not bump generation');
  assert.equal(ring.latest().frame, 2, 'stale frame must not overwrite newer frame');
  assert.deepEqual([...ring.latestFloat32()], [...frameVals[1]]);
  assert.equal(staging[0].unmapCalls, 1);
  assert.equal(ring.pending, 1);

  // Freed slot can immediately be reused for frame 4!
  const f4 = new Float32Array([100, 200, 300, 400]);
  device.queue.writeBuffer(srcBuf, 0, f4);
  const enc4 = device.createCommandEncoder();
  assert.equal(ring.encodeCopy(enc4, srcBuf), true);
  device.queue.submit([enc4.finish()]);
  const p4 = ring.onSubmitted();
  assert.equal(mapControls.length, 4);

  // Dispose while frame 3 (mapControls[2]) and frame 4 (mapControls[3]) are STILL in flight!
  ring.dispose();
  assert.equal(ring.disposed, true);
  assert.equal(ring.pending, 0);
  for (const s of staging) assert.equal(s.destroyed, true);
  assert.equal(ring.encodeCopy(device.createCommandEncoder(), srcBuf), false);

  // Resolving/rejecting in-flight mapAsync after dispose must NOT throw or update snapshot
  mapControls[2].resolve();
  mapControls[3].reject(new Error('device lost'));
  assert.equal(await pendingPromises[2], false);
  assert.equal(await p4, false);
  assert.equal(ring.latest().generation, 1);
  assert.deepEqual([...ring.latestFloat32()], [...frameVals[1]]);
});

test('G1+G2 integration on fake-gpu: ComputeGraphRunner.encode + ReadbackRing in 1 submit with 0 leaks', async () => {
  const adapter = await navigator.gpu.requestAdapter();
  const dev = await adapter.requestDevice();
  log.errors.length = 0;

  const graph = defineComputeGraph((g) => {
    const a = g.input('a', 'f32');
    g.output('out', a.map((v) => v.mul(2.0)));
  });
  const runner = graph.createRunner(dev);
  const ring = createReadbackRing(dev, 32, { slots: 3 });

  const submitsBefore = log.submits;
  const enc = dev.createCommandEncoder();
  const encRes = runner.encode(enc, { inputs: { a: new Float32Array(8) } });
  assert.equal(ring.encodeCopy(enc, encRes.outputs.out, 0, 32), true);
  assert.equal(log.submits, submitsBefore, 'neither encode() nor encodeCopy() may call queue.submit()');

  dev.queue.submit([enc.finish()]);
  assert.equal(log.submits, submitsBefore + 1);
  assert.equal(await ring.onSubmitted(), true);
  assert.equal(ring.latest().generation, 1);
  assert.equal(ring.latest().frame, 1);
  assert.equal(log.errors.length, 0, `unexpected GPU errors: ${log.errors.join('; ')}`);

  ring.dispose();
  runner.destroy();
  assert.equal(memory(dev).bytes, 0, 'all buffers must be freed');
});

test('G5-upload: uploadTexture() supports all 15 formats with exact block-aligned bytesPerRow & tail-mip copy extents', () => {
  const FORMATS = [
    ['rgba8unorm', 1, 4],
    ['rgba8unorm-srgb', 1, 4],
    ['rgba16float', 1, 8],
    ['rg16float', 1, 4],
    ['r32float', 1, 4],
    ['r16float', 1, 2],
    ['bc1-rgba-unorm', 4, 8],
    ['bc1-rgba-unorm-srgb', 4, 8],
    ['bc3-rgba-unorm', 4, 16],
    ['bc3-rgba-unorm-srgb', 4, 16],
    ['bc4-r-unorm', 4, 8],
    ['bc5-rg-unorm', 4, 16],
    ['bc6h-rgb-ufloat', 4, 16],
    ['bc7-rgba-unorm', 4, 16],
    ['bc7-rgba-unorm-srgb', 4, 16],
  ];

  for (const [format, blockSize, bpb] of FORMATS) {
    const { device, writeTextures } = makeTraceDevice(['texture-compression-bc']);
    // 5-level full mip chain: 16x16 -> 8x8 -> 4x4 -> 2x2 -> 1x1
    const dims = [16, 8, 4, 2, 1];
    const mipLevels = dims.map((d) => {
      const blocks = Math.max(1, Math.ceil(d / blockSize));
      return new Uint8Array(blocks * blocks * bpb);
    });

    const uploaded = uploadTexture(device, {
      dimension: '2d',
      format,
      width: 16,
      height: 16,
      mipLevels,
      checkFeatures: true,
    });

    assert.equal(uploaded.width, 16);
    assert.equal(uploaded.height, 16);
    assert.equal(uploaded.depthOrArrayLayers, 1);
    assert.equal(uploaded.mipLevelCount, 5);
    assert.equal(uploaded.format, format);
    assert.equal(uploaded.viewDimension, '2d');
    assert.equal(writeTextures.length, 5, `${format}: expected 5 mip writeTexture calls`);

    for (let m = 0; m < 5; m++) {
      const wt = writeTextures[m];
      const expectedBlocks = Math.max(1, Math.ceil(dims[m] / blockSize));
      const expectedCopyDim = blockSize === 4 ? expectedBlocks * 4 : dims[m];
      assert.equal(wt.mipLevel, m, `${format} mip ${m} level`);
      assert.equal(wt.layout.bytesPerRow, expectedBlocks * bpb, `${format} mip ${m} bytesPerRow`);
      assert.equal(wt.layout.rowsPerImage, expectedBlocks, `${format} mip ${m} rowsPerImage`);
      assert.deepEqual(wt.size, [expectedCopyDim, expectedCopyDim, 1], `${format} mip ${m} copySize`);
    }

    // Explicitly verify 2x2 and 1x1 tail mips round up to 4x4 copy extents for BC formats!
    if (blockSize === 4) {
      assert.deepEqual(writeTextures[3].size, [4, 4, 1], `${format}: 2x2 tail mip must use 4x4 copy extent`);
      assert.deepEqual(writeTextures[4].size, [4, 4, 1], `${format}: 1x1 tail mip must use 4x4 copy extent`);
      assert.equal(writeTextures[4].layout.bytesPerRow, bpb);
      assert.equal(writeTextures[4].layout.rowsPerImage, 1);
    }

    uploaded.dispose();
    assert.equal(uploaded.texture.destroyed, true);
  }
});

test('G5-upload: uploadTexture() handles 3D HDR volumes (halving depth per mip) and 6-face Cube textures (packed & per-face)', async () => {
  // 1. 3D rgba16float lighting volume (16x8x4 -> 8x4x2 -> 4x2x1)
  const t3d = makeTraceDevice();
  const volMips = [
    new Uint16Array(16 * 8 * 4 * 4),
    new Uint16Array(8 * 4 * 2 * 4),
    new Uint16Array(4 * 2 * 1 * 4),
  ];
  const vol = uploadTexture(t3d.device, {
    dimension: '3d',
    format: 'rgba16float',
    width: 16,
    height: 8,
    depthOrArrayLayers: 4,
    mipLevels: volMips,
    label: 'probe_volume',
  });
  assert.equal(vol.texture.desc.dimension, '3d');
  assert.deepEqual(vol.texture.desc.size, [16, 8, 4]);
  assert.equal(vol.mipLevelCount, 3);
  assert.equal(vol.viewDimension, '3d');
  assert.equal(vol.view.viewDesc.dimension, '3d');
  assert.equal(vol.view.viewDesc.arrayLayerCount, undefined, '3D texture view must not set arrayLayerCount');
  assert.equal(t3d.writeTextures.length, 3);
  assert.deepEqual(t3d.writeTextures[0].size, [16, 8, 4]);
  assert.equal(t3d.writeTextures[0].layout.bytesPerRow, 16 * 8);
  assert.equal(t3d.writeTextures[0].layout.rowsPerImage, 8);
  assert.deepEqual(t3d.writeTextures[1].size, [8, 4, 2]);
  assert.equal(t3d.writeTextures[1].layout.bytesPerRow, 8 * 8);
  assert.equal(t3d.writeTextures[1].layout.rowsPerImage, 4);
  assert.deepEqual(t3d.writeTextures[2].size, [4, 2, 1]);
  assert.equal(t3d.writeTextures[2].layout.bytesPerRow, 4 * 8);
  assert.equal(t3d.writeTextures[2].layout.rowsPerImage, 2);
  vol.dispose();

  // 2. Cube BC6H packed full mip chain (8x8x6 -> 4x4x6 -> 2x2x6) — depth stays 6 on all mips!
  const tCubePacked = makeTraceDevice(['texture-compression-bc']);
  const cubePacked = uploadTexture(tCubePacked.device, {
    dimension: 'cube',
    format: 'bc6h-rgb-ufloat',
    width: 8,
    height: 8,
    mipLevels: [
      new Uint8Array(2 * 2 * 16 * 6), // 8x8 -> 2x2 blocks * 16 B * 6 faces
      new Uint8Array(1 * 1 * 16 * 6), // 4x4 -> 1x1 block * 16 B * 6 faces
      new Uint8Array(1 * 1 * 16 * 6), // 2x2 -> 1x1 block * 16 B * 6 faces (4x4 copy extent!)
    ],
  });
  assert.equal(cubePacked.texture.desc.dimension, '2d');
  assert.deepEqual(cubePacked.texture.desc.size, [8, 8, 6]);
  assert.equal(cubePacked.depthOrArrayLayers, 6);
  assert.equal(cubePacked.mipLevelCount, 3);
  assert.equal(cubePacked.viewDimension, 'cube');
  assert.equal(cubePacked.view.viewDesc.arrayLayerCount, 6);
  assert.deepEqual(tCubePacked.writeTextures.map((w) => w.size), [
    [8, 8, 6],
    [4, 4, 6],
    [4, 4, 6],
  ]);
  assert.deepEqual(tCubePacked.writeTextures.map((w) => w.layout.bytesPerRow), [32, 16, 16]);
  assert.deepEqual(tCubePacked.writeTextures.map((w) => w.layout.rowsPerImage), [2, 1, 1]);
  cubePacked.dispose();

  // 3. Cube per-face array upload (6 individual face buffers per mip)
  const tCubeFaces = makeTraceDevice();
  const cubeFaces = uploadTexture(tCubeFaces.device, {
    dimension: 'cube',
    format: 'rgba8unorm',
    width: 4,
    height: 4,
    mipLevels: [
      { faces: Array.from({ length: 6 }, () => new Uint8Array(4 * 4 * 4)) },
      { faces: Array.from({ length: 6 }, () => new Uint8Array(2 * 2 * 4)) },
    ],
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
  });
  assert.equal(tCubeFaces.writeTextures.length, 12);
  assert.equal(cubeFaces.texture.desc.usage, GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST);
  for (let face = 0; face < 6; face++) {
    assert.deepEqual(tCubeFaces.writeTextures[face].origin, [0, 0, face]);
    assert.deepEqual(tCubeFaces.writeTextures[face].size, [4, 4, 1]);
    assert.deepEqual(tCubeFaces.writeTextures[6 + face].origin, [0, 0, face]);
    assert.deepEqual(tCubeFaces.writeTextures[6 + face].size, [2, 2, 1]);
  }
  cubeFaces.dispose();

  // 4. Validation errors & fake-gpu 0-leak smoke test
  assert.throws(() => uploadTexture(t3d.device, { format: 'not-a-format', width: 4, height: 4 }), /unsupported texture format/);
  assert.throws(() => uploadTexture(t3d.device, { dimension: 'cube', width: 4, height: 4, depthOrArrayLayers: 4 }), /multiple of 6/);
  assert.throws(() => uploadTexture(t3d.device, { format: 'bc7-rgba-unorm', width: 8, height: 8, data: new Uint8Array(16) }), /data too small/);
  assert.throws(() => uploadTexture(t3d.device, { format: 'bc7-rgba-unorm', width: 4, height: 4, data: new Uint8Array(16), checkFeatures: true }), /texture-compression-bc/);

  const adapter = await navigator.gpu.requestAdapter();
  const dev = await adapter.requestDevice();
  log.errors.length = 0;
  const fgTex = uploadTexture(dev, {
    dimension: '3d',
    format: 'rgba16float',
    width: 8,
    height: 8,
    depthOrArrayLayers: 4,
    data: new Uint16Array(8 * 8 * 4 * 4),
  });
  assert.equal(log.errors.length, 0);
  fgTex.dispose();
  assert.equal(memory(dev).bytes, 0);
});
