// Launch v1.7.2 Wave 1 Lane 2 Regression Suite
// Covers all 16 Medium defects: #59-#65, #67-#73, #97-#98 across Field, ComputeGraph, Meshlet, and WASM.

import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

import {
  defineComputeGraph,
  compileComputeGraph,
  ComputeGraphRunner,
  compileSdfCpu,
  compileVertexField,
  buildDisplacedVertexWgsl,
} from '../src/field/index.mjs';
import {
  buildMeshletHierarchy,
  attachMeshletRuntime,
  MESHLET_BVH_CULL_WGSL,
  MESHLET_CULL_WGSL,
} from '../src/meshlet/index.mjs';
import { createVisBufferController } from '../src/meshlet/visbuffer.mjs';
import {
  SwVisRasterizer,
  CS_SW_CLUSTER_SPLIT_WGSL,
  CS_SW_RASTER_DEPTH_WGSL,
  SW_HIT_STRIDE_U32,
} from '../src/meshlet/sw-raster.mjs';
import { buildDagPages, createDagPageStreamer } from '../src/meshlet/stream.mjs';
import { sphere } from '../src/geom/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import {
  WASM_ABI_VERSION,
  loadMeshletWasm,
  loadBvhWasm,
  buildMeshletDagWasm,
  buildCwbvhWasm,
} from '../src/wasm/index.mjs';
import { install, canvas, devices, log, memory } from './helpers/fake-gpu.mjs';

const ROOT = path.resolve(new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1'));
const BALL = sphere(1, 24, 16);

let _naga = undefined;
async function getNaga() {
  if (_naga !== undefined) return _naga;
  try {
    const loaderUrl = pathToFileURL(path.resolve(ROOT, '..', 'gelatin-three-bridge', 'src', 'glsl-bridge-loader.mjs')).href;
    const mod = await import(loaderUrl);
    _naga = await mod.loadGlslBridge();
  } catch {
    _naga = null;
  }
  return _naga;
}

function assertNagaValid(naga, code, label) {
  if (!naga) return;
  const res = naga.validateWgsl(code);
  assert.equal(res.ok, true, `Naga rejected ${label}: ${res.error}\n${code}`);
}

/** Build a tiny valid WASM binary from section entries for stubbing reserve_* and count getters. */
function encodeUleb(n) {
  const out = [];
  let v = n >>> 0;
  do {
    let b = v & 0x7f;
    v >>>= 7;
    if (v !== 0) b |= 0x80;
    out.push(b);
  } while (v !== 0);
  return out;
}
function encodeSleb(n) {
  const out = [];
  let v = n | 0;
  let more = true;
  while (more) {
    let b = v & 0x7f;
    v >>= 7;
    if ((v === 0 && (b & 0x40) === 0) || (v === -1 && (b & 0x40) !== 0)) more = false;
    else b |= 0x80;
    out.push(b);
  }
  return out;
}
function encodeStr(s) {
  const bytes = [...Buffer.from(s, 'utf8')];
  return [...encodeUleb(bytes.length), ...bytes];
}
function wasmSection(id, body) {
  return [id, ...encodeUleb(body.length), ...body];
}
/**
 * Build a minimal valid WASM module exporting `memory` (1 page = 64 KiB) and a list of
 * constant-returning functions `[{ name, params: number, ret: 'i32' | 'void', value?: number }]`.
 */
function buildStubWasm(funcs) {
  const typeMap = new Map();
  const types = [];
  const fnTypeIdx = [];
  for (const fn of funcs) {
    const sigKey = `${fn.params}:${fn.ret}`;
    let ti = typeMap.get(sigKey);
    if (ti === undefined) {
      ti = types.length;
      typeMap.set(sigKey, ti);
      const pBytes = new Array(fn.params).fill(0x7f); // i32
      const rBytes = fn.ret === 'void' ? [] : [0x7f];
      types.push([0x60, ...encodeUleb(pBytes.length), ...pBytes, ...encodeUleb(rBytes.length), ...rBytes]);
    }
    fnTypeIdx.push(ti);
  }
  const typeSec = wasmSection(1, [...encodeUleb(types.length), ...types.flat()]);
  const funcSec = wasmSection(3, [...encodeUleb(fnTypeIdx.length), ...fnTypeIdx.map((i) => encodeUleb(i)).flat()]);
  const memSec = wasmSection(5, [1, 0x00, 1]); // 1 memory, min 1 page
  const exportsList = [
    [...encodeStr('memory'), 0x02, 0x00],
    ...funcs.map((fn, idx) => [...encodeStr(fn.name), 0x00, ...encodeUleb(idx)]),
  ];
  const expSec = wasmSection(7, [...encodeUleb(exportsList.length), ...exportsList.flat()]);
  const bodies = funcs.map((fn) => {
    const code = fn.ret === 'void' ? [0x00, 0x0b] : [0x00, 0x41, ...encodeSleb(fn.value ?? 0), 0x0b];
    return [...encodeUleb(code.length), ...code];
  });
  const codeSec = wasmSection(10, [...encodeUleb(bodies.length), ...bodies.flat()]);
  return new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, ...typeSec, ...funcSec, ...memSec, ...expSec, ...codeSec]);
}

function makeRecordingDevice({ maxWgPerDim = 65535, shaderError = null, popError = null } = {}) {
  const dispatches = [];
  const clears = [];
  const bindingsByPass = [];
  const dev = {
    limits: {
      maxComputeWorkgroupsPerDimension: maxWgPerDim,
      maxStorageBufferBindingSize: 1 << 30,
      maxBufferSize: 1 << 30,
      maxUniformBufferBindingSize: 65536,
    },
    queue: { writeBuffer() {}, submit() {} },
    createBuffer(desc) { return { size: desc.size, usage: desc.usage, destroy() {} }; },
    createBindGroupLayout(desc) { return { entries: desc.entries }; },
    createPipelineLayout(desc) { return desc; },
    createShaderModule(desc) {
      return {
        code: desc.code,
        getCompilationInfo: async () => ({
          messages: shaderError ? [{ type: 'error', message: shaderError, lineNum: 1, linePos: 1 }] : [],
        }),
      };
    },
    createComputePipeline(desc) { return { entryPoint: desc.compute.entryPoint, code: desc.compute.module.code }; },
    createBindGroup(desc) { return { layout: desc.layout, entries: desc.entries }; },
    pushErrorScope() {},
    popErrorScope: async () => (popError ? { message: popError } : null),
    createCommandEncoder() {
      return {
        copyBufferToBuffer() {},
        clearBuffer(buf, off = 0, size) { clears.push({ buf, off, size }); },
        beginComputePass() {
          let curPipe = null;
          let curBg = null;
          return {
            setPipeline(p) { curPipe = p; },
            setBindGroup(_slot, bg) { curBg = bg; },
            dispatchWorkgroups(x, y = 1, z = 1) {
              dispatches.push({ kind: 'direct', ep: curPipe?.entryPoint, x, y, z });
              bindingsByPass.push({ ep: curPipe?.entryPoint, count: curBg?.entries?.length ?? 0 });
            },
            dispatchWorkgroupsIndirect(buf, off) {
              dispatches.push({ kind: 'indirect', ep: curPipe?.entryPoint, buf, off });
              bindingsByPass.push({ ep: curPipe?.entryPoint, count: curBg?.entries?.length ?? 0 });
            },
            end() {},
          };
        },
        finish() { return {}; },
      };
    },
  };
  return { dev, dispatches, clears, bindingsByPass };
}

// ============================================================================
// #59 — compact() output dynamically sized on GPU for reduce/prefixSum/radixSort/map
// ============================================================================

test('#59: compact() propagates dynamic count to reduce, prefixSum, radixSort & map (CPU parity + GPU dynCountBuf + clearBuffer + Naga)', async () => {
  const naga = await getNaga();

  const gMin = defineComputeGraph((g) => {
    const a = g.input('a', 'f32');
    const kept = a.compact((v) => v.gt(10));
    const minVal = kept.reduce('min');
    const scanVal = kept.prefixSum({ exclusive: false });
    const mapped = kept.map((v) => v.mul(2));
    g.output('kept', kept);
    g.output('count', kept.count);
    g.output('min', minVal);
    g.output('scan', scanVal);
    g.output('mapped', mapped);
  });

  // CPU exact parity
  const cpuMin = gMin.createRunner().runCpu({ a: [1, 20, 2, 30, 3, 40, 4, 50] });
  assert.deepEqual([...cpuMin.kept], [20, 30, 40, 50]);
  assert.equal(cpuMin.count[0], 4);
  assert.equal(cpuMin.min[0], 20);
  assert.deepEqual([...cpuMin.scan], [20, 50, 90, 140]);
  assert.deepEqual([...cpuMin.mapped], [40, 60, 80, 100]);

  // GPU compiled passes carry dynamicCountId / indirectDispatch & validate in Naga
  const redPass = gMin.compiled.passes.find((p) => p.kind === 'reduce');
  const scanPass = gMin.compiled.passes.find((p) => p.kind === 'prefixSum');
  const mapPass = gMin.compiled.passes.find((p) => p.kind === 'map');
  assert.ok(redPass.dynamicCountId, 'reduce after compact must track dynamicCountId');
  assert.match(redPass.wgsl, /dynCountBuf\[0u\]/, 'reduce WGSL must guard against dynCountBuf[0u]');
  assert.ok(scanPass.dynamicCountId, 'prefixSum after compact must track dynamicCountId');
  assert.match(scanPass.wgsl, /dynCountBuf\[0u\]/, 'prefixSum WGSL must guard against dynCountBuf[0u]');
  assert.ok(mapPass.indirectDispatch, 'map after compact must automatically dispatch indirectly from compact count');
  assert.ok(gMin.compiled.maxStorageBuffersUsed <= 8);

  for (const p of gMin.compiled.passes) {
    assertNagaValid(naga, p.wgsl, `#59:${p.id}`);
    if (p.predWgsl) assertNagaValid(naga, p.predWgsl, `#59:${p.id}:pred`);
    if (p.scanWgsl) assertNagaValid(naga, p.scanWgsl, `#59:${p.id}:scan`);
  }

  // RadixSort after compact
  const gSort = defineComputeGraph((g) => {
    const k = g.input('k', 'u32');
    const kept = k.compact((x) => x.gt(100));
    const sorted = kept.radixSort({ bits: 16, radixBits: 4 });
    g.output('sorted', sorted);
    g.output('count', kept.count);
  });
  const cpuSort = gSort.createRunner().runCpu({ k: [500, 1, 300, 2, 200, 3] });
  assert.deepEqual([...cpuSort.sorted], [200, 300, 500]);
  assert.equal(cpuSort.count[0], 3);

  const sortPass = gSort.compiled.passes.find((p) => p.kind === 'radixSort');
  assert.ok(sortPass.dynamicCountId, 'radixSort after compact must track dynamicCountId');
  assert.equal(sortPass.storageBufferCount, 7, 'radixSort + dynCountBuf stays within 8 storage buffers');
  assert.match(sortPass.wgsl, /dynCountBuf\[0u\]/, 'radixSort WGSL must guard histogram & scatter against dynCountBuf[0u]');
  for (const p of gSort.compiled.passes) {
    assertNagaValid(naga, p.wgsl, `#59:sort:${p.id}`);
    if (p.predWgsl) assertNagaValid(naga, p.predWgsl, `#59:sort:${p.id}:pred`);
    if (p.scanWgsl) assertNagaValid(naga, p.scanWgsl, `#59:sort:${p.id}:scan`);
  }

  // Verify runGpu() and encode() clear countBuf before scatter & bind dynCountBuf
  const { dev, clears, dispatches } = makeRecordingDevice();
  const runner = gMin.createRunner(dev);
  const handle = runner.runGpu(dev, { a: [1, 20, 2, 30, 3, 40, 4, 50] });
  assert.ok(clears.length >= 1, 'runGpu must clear compact countBuf before scatter');
  assert.ok(dispatches.some((d) => d.kind === 'indirect'), 'downstream map after compact must execute via indirect dispatch');
  assert.equal(await handle.validation, null);
  handle.destroy();

  clears.length = 0;
  const enc = dev.createCommandEncoder();
  const encRes = runner.encode(enc, { inputs: { a: [1, 20, 2, 30, 3, 40, 4, 50] } });
  assert.ok(clears.length >= 1, 'encode() must clear compact countBuf before scatter');
  assert.equal(await encRes.validation, null);
  runner.destroy();
});

// ============================================================================
// #60 & #61 — Type checking, clamp/mix/fma broadcast, shift u32, integer slab loads, validation errors
// ============================================================================

test('#60 & #61: expression type checking, vec3 clamp/mix/fma scalar broadcast, u32 shift, int-vec slab load, and GPU validation surfacing', async () => {
  const naga = await getNaga();

  // (1) vec3 clamp with scalar uniforms: CPU clamps properly & WGSL splats bounds cleanly (Naga valid)
  const gClamp = defineComputeGraph((g) => {
    const lo = g.uniform('lo', 'f32', 0.0);
    const hi = g.uniform('hi', 'f32', 1.0);
    const a = g.input('a', 'vec3');
    g.output('out', a.map((x) => x.clamp(lo, hi)));
  });
  const clampCpu = gClamp.createRunner().runCpu({ a: [[-5, 0.5, 9]] });
  assert.deepEqual(clampCpu.out, [[0, 0.5, 1]]);
  assertNagaValid(naga, gClamp.compiled.passes[0].wgsl, '#60:clamp-vec3');

  // (2) Mixed scalar kind f32 + u32 (h.index) MUST throw TypeError; explicit .toF32() works
  assert.throws(
    () => defineComputeGraph((g) => {
      const a = g.input('a', 'f32');
      g.output('out', a.map((x, h) => x.add(h.index)));
    }),
    TypeError,
    'f32 + u32 without cast must throw TypeError',
  );
  const gCast = defineComputeGraph((g) => {
    const a = g.input('a', 'f32');
    g.output('out', a.map((x, h) => x.add(h.index.toF32())));
  });
  assert.deepEqual([...gCast.createRunner().runCpu({ a: [10, 20, 30] }).out], [10, 21, 32]);
  assertNagaValid(naga, gCast.compiled.passes[0].wgsl, '#60:explicit-toF32');

  // (3) i32 .shl(2) and .shr(1) emit u32 shift amounts (2u / 1u), NOT 2i
  const gShift = defineComputeGraph((g) => {
    const a = g.input('a', 'i32');
    const b = g.input('b', 'i32');
    g.output('l', a.map((x) => x.shl(2)));
    g.output('r', g.map([a, b], ([x, s]) => x.shr(s)));
  });
  const shiftCpu = gShift.createRunner().runCpu({ a: [3, -4], b: [1, 1] });
  assert.deepEqual([...shiftCpu.l], [12, -16]);
  assert.deepEqual([...shiftCpu.r], [1, -2]);
  for (const p of gShift.compiled.passes) {
    assert.doesNotMatch(p.wgsl, /<<\s*2i/, 'shift amount must not be emitted as signed i32 literal');
    assertNagaValid(naga, p.wgsl, `#60:shift:${p.id}`);
  }

  // (4) > 6 map inputs where packed inputs include vec3u & vec2i -> slab load emits typed integer vectors
  const gSlab = defineComputeGraph((g) => {
    const ins = [];
    for (let i = 0; i < 6; i++) ins.push(g.input(`f${i}`, 'f32'));
    const vu = g.input('vu', 'vec3u');
    const vi = g.input('vi', 'vec2i');
    ins.push(vu, vi);
    g.output('out', g.map(ins, (vals) => {
      let s = vals[0];
      for (let i = 1; i < 6; i++) s = s.add(vals[i]);
      return s.add(vals[6].x.toF32()).add(vals[7].y.toF32());
    }));
  });
  const slabPass = gSlab.compiled.passes[0];
  assert.ok(slabPass.packedInputs.some((p) => p.type === 'vec3u'), 'vec3u must be packed into slab');
  assert.match(slabPass.wgsl, /vec3<u32>\(/, 'emitSlabLoadWgsl must emit vec3<u32>');
  assert.match(slabPass.wgsl, /vec2<i32>\(/, 'emitSlabLoadWgsl must emit vec2<i32>');
  assertNagaValid(naga, slabPass.wgsl, '#60:int-vec-slab');

  // (5) #61: runCpu mix(vec3, vec3, scalar uniform) + fma(vec3, vec3, scalar) broadcast scalar cleanly
  const gMix = defineComputeGraph((g) => {
    const t = g.uniform('t', 'f32', 0.5);
    const a = g.input('a', 'vec3');
    const b = g.input('b', 'vec3');
    g.output('mixed', g.map([a, b], ([x, y], h) => h.mix(x, y, t)));
    g.output('fmad', g.map([a, b], ([x, y], h) => h.fma(x, y, t)));
  });
  const mixCpu = gMix.createRunner().runCpu({ a: [[0, 0, 0]], b: [[2, 4, 6]] });
  assert.deepEqual(mixCpu.mixed, [[1, 2, 3]]);
  assert.deepEqual(mixCpu.fmad, [[0.5, 0.5, 0.5]]);
  for (const p of gMix.compiled.passes) assertNagaValid(naga, p.wgsl, `#61:${p.id}`);

  // (6) Validation error surfacing in runGpu() and encode()
  const { dev: errDev } = makeRecordingDevice({ shaderError: 'synthetic WGSL type error' });
  const errRunner = gClamp.createRunner(errDev);
  const errHandle = errRunner.runGpu(errDev, { a: [[0, 0, 0]] });
  const valErr = await errHandle.validation;
  assert.ok(valErr instanceof Error, 'validation promise must resolve to Error on shader compilation failure');
  assert.match(valErr.message, /synthetic WGSL type error/);
  assert.equal(errRunner.lastValidationError, valErr);
  errHandle.destroy();
  errRunner.destroy();
});

// ============================================================================
// #62 — compileSdfCpu().ao([x,y,z]) array form matches scalar form
// ============================================================================

test('#62: compileSdfCpu().ao([x,y,z]) array form matches scalar form and preserves trailing positional arguments', () => {
  const sdf = compileSdfCpu((f) => f.neg(f.sdfBox(f.pos, f.vec3(1, 1, 1))));
  const aoScalar = sdf.ao(0, -0.999, 0);
  const aoArray = sdf.ao([0, -0.999, 0]);
  assert.equal(aoScalar, 1);
  assert.equal(aoArray, aoScalar, 'array form ao([x,y,z]) must match scalar form ao(x,y,z)');

  // Also test non-default trailing arguments (steps, stepSize, t)
  const sdfAnim = compileSdfCpu((f) => f.sdfSphere(f.pos.sub(f.vec3(0, f.time, 0)), 1.0));
  const a1 = sdfAnim.ao(0.2, 0.5, 0.3, 4, 0.12, 0.25);
  const a2 = sdfAnim.ao([0.2, 0.5, 0.3], 4, 0.12, 0.25);
  assert.ok(Math.abs(a1 - a2) < 1e-12, `expected exact match for custom args: ${a1} vs ${a2}`);
});

// ============================================================================
// #63 — Vertex forward-mode AD for sdfSphere & sdfBox
// ============================================================================

test('#63: vertex forward-mode AD computes accurate non-zero analytic derivatives for sdfSphere and sdfBox (CPU + Naga WGSL)', async () => {
  const naga = await getNaga();
  const norm3 = (v) => {
    const l = Math.hypot(v[0], v[1], v[2]) || 1;
    return [v[0] / l, v[1] / l, v[2] / l];
  };
  const fdNormal = (compiled, pos, normal, eps = 1e-4) => {
    const e = (p) => compiled.evalVertexCpu({ pos: p, normal }).displacedPosition;
    const px = e([pos[0] + eps, pos[1], pos[2]]), mx = e([pos[0] - eps, pos[1], pos[2]]);
    const pz = e([pos[0], pos[1], pos[2] + eps]), mz = e([pos[0], pos[1], pos[2] - eps]);
    const tx = [px[0] - mx[0], px[1] - mx[1], px[2] - mx[2]];
    const tz = [pz[0] - mz[0], pz[1] - mz[1], pz[2] - mz[2]];
    // cross(tz, tx) for Y-up plane
    return norm3([tz[1] * tx[2] - tz[2] * tx[1], tz[2] * tx[0] - tz[0] * tx[2], tz[0] * tx[1] - tz[1] * tx[0]]);
  };

  // sdfSphere displacement
  const cSphere = compileVertexField((f) => ({
    positionOffset: f.normal.mul(f.sdfSphere(f.pos.sub(f.vec3(0.5, 0.0, 0.0)), 1.0)).mul(0.3),
  }));
  assert.equal(cSphere.usesAnalyticalAd, true);
  const sp = cSphere.evalVertexCpu({ pos: [0, 0, 0], normal: [0, 1, 0] });
  const spFd = fdNormal(cSphere, [0, 0, 0], [0, 1, 0]);
  assert.ok(Math.abs(sp.vertexNormal[0]) > 0.1, `sdfSphere analytic normal must tilt (got ${sp.vertexNormal})`);
  for (let k = 0; k < 3; k++) {
    assert.ok(Math.abs(sp.vertexNormal[k] - spFd[k]) < 1e-3, `sdfSphere AD normal[${k}] mismatch: ${sp.vertexNormal[k]} vs FD ${spFd[k]}`);
  }
  assertNagaValid(naga, buildDisplacedVertexWgsl(cSphere, { pass: 'depth' }), '#63:sdfSphere:depth');
  assertNagaValid(naga, buildDisplacedVertexWgsl(cSphere, { pass: 'pbr' }), '#63:sdfSphere:pbr');

  // sdfBox displacement (test both outside and inside box!)
  const cBox = compileVertexField((f) => ({
    positionOffset: f.normal.mul(f.sdfBox(f.pos.sub(f.vec3(0.5, 0.2, 0.1)), f.vec3(0.4, 0.3, 0.2))).mul(0.3),
  }));
  assert.equal(cBox.usesAnalyticalAd, true);
  for (const pt of [[0.0, 0.0, 0.0], [0.85, 0.25, 0.12]]) {
    const bx = cBox.evalVertexCpu({ pos: pt, normal: [0, 1, 0] });
    const bxFd = fdNormal(cBox, pt, [0, 1, 0]);
    for (let k = 0; k < 3; k++) {
      assert.ok(Math.abs(bx.vertexNormal[k] - bxFd[k]) < 1e-3, `sdfBox AD normal[${k}] at ${pt} mismatch: ${bx.vertexNormal[k]} vs FD ${bxFd[k]}`);
    }
  }
  assertNagaValid(naga, buildDisplacedVertexWgsl(cBox, { pass: 'depth' }), '#63:sdfBox:depth');
  assertNagaValid(naga, buildDisplacedVertexWgsl(cBox, { pass: 'pbr' }), '#63:sdfBox:pbr');
});

// ============================================================================
// #64 — compileVertexField clampLoops & maxLoopIterations
// ============================================================================

test('#64: compileVertexField honors clampLoops and enforces maxLoopIterations cap', () => {
  const mkLoop = (n) => (f) => {
    const acc = f.Var(0.0);
    f.Loop(n, () => acc.addAssign(1.0));
    return { positionOffset: f.normal.mul(acc.mul(0.01)) };
  };

  // clampLoops: true clamps Loop(1000) to MAX_LOOP_ITERATIONS (256) with diagnostic instead of throwing
  const clamped = compileVertexField(mkLoop(1000), { clampLoops: true });
  assert.ok(clamped.diagnostics.some((d) => d.code === 'TDR_LOOP_CLAMPED'));
  assert.ok(Math.abs(clamped.evalVertexCpu({ pos: [0, 0, 0], normal: [0, 1, 0] }).positionOffset[1] - 2.56) < 1e-4);

  // maxLoopIterations: 16 rejects Loop(100)
  assert.throws(
    () => compileVertexField(mkLoop(100), { maxLoopIterations: 16 }),
    /TDR loop bound exceeded.*16/,
  );

  // maxLoopIterations: 16 + clampLoops: true clamps Loop(100) to 16 iterations
  const capped = compileVertexField(mkLoop(100), { maxLoopIterations: 16, clampLoops: true });
  assert.ok(Math.abs(capped.evalVertexCpu({ pos: [0, 0, 0], normal: [0, 1, 0] }).positionOffset[1] - 0.16) < 1e-4);
});

// ============================================================================
// #65 — Bool uniforms stored as u32 in uniform struct
// ============================================================================

test('#65: bool uniforms in compileVertexField are stored as u32 in G4FieldUniforms and pass Naga validation', async () => {
  const naga = await getNaga();
  const c = compileVertexField((f) => ({
    positionOffset: f.select(f.uniform('wave', 'bool', true), f.normal.mul(0.1), f.vec3(0, 0, 0)),
  }));
  assert.match(c.wgsl, /struct G4FieldUniforms\s*\{\s*u_wave\s*:\s*u32,/);
  assert.match(c.wgsl, /\(u\.u_wave != 0u\)/);
  assertNagaValid(naga, buildDisplacedVertexWgsl(c, { pass: 'depth' }), '#65:bool-uniform:depth');
  assertNagaValid(naga, buildDisplacedVertexWgsl(c, { pass: 'pbr' }), '#65:bool-uniform:pbr');
});

// ============================================================================
// #67 — maxComputeWorkgroupsPerDimension 2D grid splitting & overflow guard
// ============================================================================

test('#67: large compute graphs split dispatches into 2D grids within maxComputeWorkgroupsPerDimension and throw RangeError if 2D exceeds limit', () => {
  const gMap = defineComputeGraph((g) => {
    const a = g.input('a', 'f32');
    g.output('out', a.map((x) => x.mul(2)));
  });

  // 5M particles (78,125 workgroups > 65535) via encode() external GPUBuffer
  const { dev: dev5M, dispatches: disp5M } = makeRecordingDevice({ maxWgPerDim: 65535 });
  const r5M = gMap.createRunner(dev5M);
  const bigBuf = dev5M.createBuffer({ size: 5_000_000 * 4, usage: 0x80 });
  r5M.encode(dev5M.createCommandEncoder(), { inputs: { a: bigBuf }, count: 5_000_000 });
  assert.equal(disp5M.length, 1);
  assert.ok(disp5M[0].x <= 65535 && disp5M[0].y <= 65535, `expected 2D split <= 65535, got ${disp5M[0].x}x${disp5M[0].y}`);
  assert.equal(disp5M[0].x, 65535);
  assert.equal(disp5M[0].y, 2);
  r5M.destroy();

  // 4.3M-key 8-bit radix sort (histBlocks = 67188 > 65535) stays <= 65535 per dimension
  const gRadix = defineComputeGraph((g) => {
    const k = g.input('k', 'u32');
    g.output('out', k.radixSort({ bits: 8, radixBits: 8 }));
  });
  const { dev: devRad, dispatches: dispRad } = makeRecordingDevice({ maxWgPerDim: 65535 });
  const rRad = gRadix.createRunner(devRad);
  const keysBuf = devRad.createBuffer({ size: 4_300_000 * 4, usage: 0x80 });
  rRad.encode(devRad.createCommandEncoder(), { inputs: { k: keysBuf }, count: 4_300_000 });
  assert.ok(dispRad.some((d) => d.y > 1), 'expected 2D grid dispatch for 67188-block histogram scan');
  for (const d of dispRad) {
    assert.ok(d.x <= 65535 && d.y <= 65535 && d.z <= 65535, `dispatch ${d.ep} exceeded 65535: ${d.x}x${d.y}x${d.z}`);
  }
  rRad.destroy();

  // Exceeding maxPerDim * maxPerDim throws RangeError naming maxComputeWorkgroupsPerDimension
  const { dev: tinyDev } = makeRecordingDevice({ maxWgPerDim: 4 });
  const rTiny = gMap.createRunner(tinyDev);
  const overBuf = tinyDev.createBuffer({ size: 2048 * 4, usage: 0x80 }); // 32 workgroups > 4*4=16
  assert.throws(
    () => rTiny.encode(tinyDev.createCommandEncoder(), { inputs: { a: overBuf }, count: 2048 }),
    (err) => err instanceof RangeError && /maxComputeWorkgroupsPerDimension/.test(err.message),
  );
  rTiny.destroy();
});

// ============================================================================
// #68 & #69 — enableLodCut:false / forcedLod clamping / range, and multi-slab cull guard
// ============================================================================

test('#68 & #69: enableLodCut:false selects LOD 0, forcedLod works independently & clamps to assetMaxLod (0..15), multi-slab culls slab>=1 & passes Naga', async () => {
  const naga = await getNaga();
  install();
  const asset = buildMeshletHierarchy(BALL, { maxLodLevels: 3 });

  // Validate modified cull WGSL with live Naga 31.0.1
  assertNagaValid(naga, MESHLET_BVH_CULL_WGSL, '#68/#69:MESHLET_BVH_CULL_WGSL');
  assertNagaValid(naga, MESHLET_CULL_WGSL, '#68/#69:MESHLET_CULL_WGSL');
  assert.match(MESHLET_BVH_CULL_WGSL, /if\(\(m\.packed>>24u\)!=0u\)\{return;\}/, '#69 must cull slab>=1 clusters in testCl');
  assert.match(MESHLET_BVH_CULL_WGSL, /if\(am\.bvhInfo\.y!=0u\)\{return;\}/, '#69 must skip slab>=1 assets in BVH pass1');
  assert.match(MESHLET_BVH_CULL_WGSL, /min\(\(fl>>4u\)&15u,ml\)/, '#68 must clamp forcedLod to asset maxLod');

  // Verify uniform flags emitted by attachMeshletRuntime for enableLodCut:false & setForcedLod(2) & setForcedLod(15)
  const r = new WebGpuCinemaRenderer({ environment: 'studio', ssao: false, ssgi: false, shadows: false, msaa: 1 });
  await r.init(canvas());
  await r.setScene({ objects: [] });
  const rt = attachMeshletRuntime(r, asset, {
    id: 'p2_lod_test',
    enableLodCut: false,
    visBuffer: false,
    castShadow: false,
  });
  await rt.whenTexturesReady();

  const dev = devices.at(-1);
  const readCullFlags = () => {
    r.render({ eye: [0, 0, 5], target: [0, 0, 0] }, 0.016, { force: true });
    // g.cull is a 512 B UNIFORM buffer; flags word is u32[35] (offset 32 + 3)
    const cullBuf = [...dev.live].find((x) => x.kind === 'buffer' && x.size === 512 && (x.usage & 0x40) !== 0 && new Uint32Array(x.mem.buffer)[32] === rt.totalClusters);
    assert.ok(cullBuf, 'expected to find 512 B meshlet cull uniform buffer');
    return new Uint32Array(cullBuf.mem.buffer)[35];
  };

  // enableLodCut: false, forcedLod: -1 => bit 8 (explicit LOD) SET, bit 4 (continuous cut) CLEAR, LOD nibble === 0
  const f0 = readCullFlags();
  assert.equal((f0 & 8) !== 0, true, 'enableLodCut:false must set explicit LOD bit (8)');
  assert.equal((f0 & 4) !== 0, false, 'enableLodCut:false must clear continuous cut bit (4)');
  assert.equal((f0 >> 4) & 15, 0, 'enableLodCut:false without forcedLod must select LOD 0');

  // setForcedLod(2) while enableLodCut is STILL false => bit 8 SET, LOD nibble === 2
  rt.setForcedLod(2);
  const f2 = readCullFlags();
  assert.equal((f2 & 8) !== 0, true, 'setForcedLod(2) with enableLodCut:false must set explicit LOD bit');
  assert.equal((f2 >> 4) & 15, 2, 'setForcedLod(2) must encode LOD 2 in bits 4..7');

  // setForcedLod(15) accepted (range aligned with maxLodLevels 1..16)
  assert.equal(rt.setForcedLod(15), 15);
  const f15 = readCullFlags();
  assert.equal((f15 >> 4) & 15, 15);

  rt.dispose();
  r.dispose();
  assert.equal(memory(dev).bytes, 0, 'zero leaked GPU bytes after #68 test');
});

// ============================================================================
// #70 — Hybrid SW rasterizer + Two-Pass Hi-Z Pass 2 runs after Pass-1 HW+SW
// ============================================================================

test('#70: VisBuffer with hybrid SW rasterizer runs two-pass Hi-Z Pass 2 after Pass-1 HW+SW merge (and passes Naga)', async () => {
  const naga = await getNaga();
  assertNagaValid(naga, CS_SW_CLUSTER_SPLIT_WGSL, '#70:CS_SW_CLUSTER_SPLIT_WGSL');
  assertNagaValid(naga, CS_SW_RASTER_DEPTH_WGSL, '#70:CS_SW_RASTER_DEPTH_WGSL');

  install();
  const r = new WebGpuCinemaRenderer({ environment: 'studio', ssao: false, ssgi: false, shadows: false, msaa: 1 });
  await r.init(canvas());
  await r.setScene({ objects: [] });

  let pass2Called = 0;
  const geomSlab = r.device.createBuffer({ size: 4096, usage: 0x80 | 0x08 });
  const dynSlab = r.device.createBuffer({ size: 4096, usage: 0x80 | 0x08 });
  const visList = r.device.createBuffer({ size: 4096, usage: 0x80 | 0x08 });
  const drawIndirect = r.device.createBuffer({ size: 96, usage: 0x100 | 0x80 | 0x08 | 0x04 });

  const vis = createVisBufferController({
    id: 'p2_sw_hiz',
    device: r.device,
    queue: r.device.queue,
    renderer: r,
    swRaster: true,
    getResources: () => ({
      geomSlab, dynSlab, visList, drawIndirect,
      maxVisClusters: 512,
      qVertWordOff: 0, mVertWordOff: 0, mTriWordOff: 0, descWordOff: 0,
      instWordOff: 0, prevInstWordOff: 0, infoWordOff: 0, matWordOff: 0,
      ownAlbedoView: r.pbrBaker.albedoView,
      ownNormalView: r.pbrBaker.normalView,
      ownOrmView: r.pbrBaker.ormView,
    }),
    getMaterialBins: () => [0],
    getDrawParams: () => ({ vizMode: 0, useOwnMat: false, hasOwnTex: false }),
    onAfterPass1Depth: () => { pass2Called++; return true; },
  });
  await vis.whenSwReady();
  assert.equal(vis.swRasterActive, true);

  // Track render/compute passes recorded during encodeVisRaster
  const enc = r.device.createCommandEncoder();
  const origBeginCompute = enc.beginComputePass.bind(enc);
  const origBeginRender = enc.beginRenderPass.bind(enc);
  const events = [];
  enc.beginComputePass = (d) => { events.push(`compute:${d?.label ?? ''}`); return origBeginCompute(d); };
  enc.beginRenderPass = (d) => { events.push(`render:${d?.label ?? (d?.colorAttachments?.[0]?.loadOp ?? '')}`); return origBeginRender(d); };

  const targets = r.getFrameGraphTargets();
  vis.prepare({ targets, width: 320, height: 180 });
  vis.renderVisBuffer(enc, { targets, width: 320, height: 180 });
  assert.equal(pass2Called, 1, 'onAfterPass1Depth MUST run even when hybrid SW split path is active');
  const p2SplitIdx = events.findIndex((e) => e === 'compute:sw-vis-split-clusters-p2');
  const p1SplitIdx = events.findIndex((e) => e === 'compute:sw-vis-split-clusters');
  assert.ok(p1SplitIdx >= 0, 'Pass-1 SW cluster split must run');
  assert.ok(p2SplitIdx > p1SplitIdx, 'Pass-2 SW cluster split must run after Pass-1 HW+SW');

  geomSlab.destroy(); dynSlab.destroy(); visList.destroy(); drawIndirect.destroy();
  vis.destroy();
  r.dispose();
  assert.equal(memory(devices.at(-1)).bytes, 0, 'zero leaked GPU bytes after #70 test');
});

// ============================================================================
// #71 — dagStreamer: true warns & does NOT allocate 512 MiB of unused VRAM
// ============================================================================

test('#71: attachMeshletRuntime with dagStreamer:true warns and avoids eager 512 MiB slab allocation', async () => {
  install();
  const asset = buildMeshletHierarchy(BALL, { maxLodLevels: 3 });
  const r = new WebGpuCinemaRenderer({ environment: 'studio', ssao: false, ssgi: false, shadows: false, msaa: 1 });
  await r.init(canvas());
  await r.setScene({ objects: [] });

  const dev = devices.at(-1);
  const beforeBytes = memory(dev).bytes;
  const rt = attachMeshletRuntime(r, asset, {
    id: 'p2_dag_lazy',
    dagStreamer: true,
    visBuffer: false,
    castShadow: false,
  });
  await rt.whenTexturesReady();

  const dag = rt.getDagStreamer();
  assert.ok(dag, 'getDagStreamer() remains available');
  assert.equal(dag.geomSlabs[0], null, 'slab 0 must not be eagerly allocated before pages commit');
  assert.equal(dag.geomSlabs[1], null, 'slab 1 must not be eagerly allocated before pages commit');
  const deltaBytes = memory(dev).bytes - beforeBytes;
  assert.ok(deltaBytes < 16 * 1024 * 1024, `dagStreamer:true must NOT allocate 512 MiB upfront (allocated ${(deltaBytes / 1048576).toFixed(2)} MiB)`);

  rt.dispose();
  r.dispose();
  assert.equal(memory(dev).bytes, 0, 'zero leaked GPU bytes after #71 test');
});

// ============================================================================
// #72 — createDagPageStreamer without rootPageData loads & pins root page
// ============================================================================

test('#72: createDagPageStreamer without rootPageData does not falsely mark root resident and fetches + pins root page', async () => {
  const asset = buildMeshletHierarchy(BALL, { maxLodLevels: 3 });
  const packed = await buildDagPages(asset, { compression: 'none' });
  const fetchedSpans = [];

  // Create streamer WITHOUT rootPageData and WITHOUT auto-transport first? No, with async fetchRange that resolves on microtask!
  let releaseFetches;
  const gate = new Promise((res) => { releaseFetches = res; });
  const streamer = createDagPageStreamer(packed.manifest, {
    opfsCache: false,
    async fetchRange(start, end) {
      fetchedSpans.push([start, end]);
      await gate;
      return packed.pagesBlob.subarray(start, end + 1);
    },
  });

  // Before fetch completes: root resident bit MUST be 0 (not falsely resident) and page table slab === 0xffffffff!
  assert.equal((streamer.pageResidentBits[0] & 1), 0, 'root page must NOT be marked resident before it is allocated');
  assert.equal(streamer.pageTable[0], 0xffffffff, 'unallocated root page table slab must be 0xffffffff');

  // Request all pages and release network fetches
  const allMask = new Uint32Array(Math.ceil(packed.manifest.pageCount / 32));
  allMask.fill(0xffffffff);
  streamer.processRequestMask(allMask, 1);
  releaseFetches();
  await streamer.flushPending();

  assert.equal((streamer.pageResidentBits[0] & 1), 1, 'root page 0 must become resident after fetch');
  assert.notEqual(streamer.pageTable[0], 0xffffffff, 'root page table slab must be valid after fetch');
  assert.equal(streamer.pool.has(0), true, 'root page 0 must be allocated in MultiSlabPool');
  assert.ok(fetchedSpans.some(([s, e]) => s <= packed.manifest.pages[0].byteOffset && e >= packed.manifest.pages[0].byteOffset), 'root page byte range must be fetched');
  streamer.dispose();
});

// ============================================================================
// #73 — SW raster hit queue clamped to baseline maxStorageBufferBindingSize at 4K/5K
// ============================================================================

test('#73: SwVisRasterizer clamps hit queue to min(maxStorageBufferBindingSize, maxBufferSize) on 4K/5K baseline devices', () => {
  install({ limits: { maxStorageBufferBindingSize: 128 * 1024 * 1024, maxBufferSize: 256 * 1024 * 1024 } });
  const dev = {
    limits: { maxStorageBufferBindingSize: 128 * 1024 * 1024, maxBufferSize: 256 * 1024 * 1024 },
    queue: { writeBuffer() {} },
    createBuffer(desc) {
      assert.ok(desc.size <= 128 * 1024 * 1024, `buffer "${desc.label}" (${desc.size} B) exceeds baseline 128 MiB limit`);
      return { label: desc.label, size: desc.size, usage: desc.usage, destroy() {} };
    },
  };
  const sw = new SwVisRasterizer(dev);

  // 4K: 3840x2160 * 2 * 12 B = 199,065,600 B > 128 MiB -> must clamp to floor(128 MiB / 12)
  sw.resize(3840, 2160);
  const expectedMaxHits = Math.floor((128 * 1024 * 1024) / (SW_HIT_STRIDE_U32 * 4));
  assert.equal(sw.maxHits, expectedMaxHits);
  assert.equal(sw.swHitQueueBuf.size, expectedMaxHits * 12);
  assert.equal(sw.swHitQueueBuf.size % 12, 0);
  const uniU32 = new Uint32Array(sw.packUniforms({ width: 3840, height: 2160 }));
  assert.equal(uniU32[16], expectedMaxHits, 'SwRasterUniforms.limits.x must match clamped maxHits');

  // 5K: 5120x2880 also stays <= 128 MiB
  sw.resize(5120, 2880);
  assert.equal(sw.maxHits, expectedMaxHits);
  assert.ok(sw.swHitQueueBuf.size <= 128 * 1024 * 1024);
  sw.dispose();
});

// ============================================================================
// #97 & #98 — WASM stage()/stageU32() null-pointer guard & exact u32 output length getters
// ============================================================================

test('#97 & #98: WASM stage rejects null reserve ptr without corrupting address 0, and meshlet/bvh avoid f32 header count rounding', async () => {
  assert.equal(WASM_ABI_VERSION, 7);
  // 1. Real meshlet.wasm keeps ABI v7 and exports exact u32 output length getters (skipped when WASM is masked in pure-JS CI)
  const realMeshlet = await loadMeshletWasm();
  if (realMeshlet) {
    assert.equal(realMeshlet.abi_version(), WASM_ABI_VERSION);
    for (const sym of ['get_quant_verts_len', 'get_meshlet_verts_len', 'get_meshlet_tris_len', 'get_bvh_nodes_len']) {
      assert.equal(typeof realMeshlet[sym], 'function', `gelatin-meshlet must export ${sym}()`);
    }
    const realDag = buildMeshletDagWasm(BALL);
    assert.equal(realDag.backend, 'wasm');
    assert.equal(realDag.quantVerts.length, realMeshlet.get_quant_verts_len());
    assert.equal(realDag.meshletVerts.length, realMeshlet.get_meshlet_verts_len());
    assert.equal(realDag.meshletTris.length, realMeshlet.get_meshlet_tris_len());
    assert.equal(realDag.bvhNodes.length, realMeshlet.get_bvh_nodes_len());
  }

  const triMesh = {
    positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
    indices: new Uint32Array([0, 1, 2]),
  };

  // Run stub WASM tests in an isolated module instance so shared WASM cache is never polluted
  const wasmIso = await import(`../src/wasm/index.mjs?p2stub=${Date.now()}`);

  // 2. #97: stub meshlet.wasm whose reserve_positions returns 0 -> RangeError, memory[0..16] untouched!
  const nullMeshletBytes = buildStubWasm([
    { name: 'abi_version', params: 0, ret: 'i32', value: WASM_ABI_VERSION },
    { name: 'reserve_positions', params: 1, ret: 'i32', value: 0 },
    { name: 'reserve_normals', params: 1, ret: 'i32', value: 0 },
    { name: 'reserve_uvs', params: 1, ret: 'i32', value: 0 },
    { name: 'reserve_indices', params: 1, ret: 'i32', value: 0 },
    { name: 'reserve_existing_attrs', params: 1, ret: 'i32', value: 0 },
    { name: 'build_meshlet_dag', params: 6, ret: 'i32', value: 0 },
    { name: 'compute_surface_derivatives', params: 3, ret: 'i32', value: 0 },
    { name: 'get_header_ptr', params: 0, ret: 'i32', value: 256 },
    { name: 'get_quant_verts_ptr', params: 0, ret: 'i32', value: 512 },
    { name: 'get_meshlet_verts_ptr', params: 0, ret: 'i32', value: 512 },
    { name: 'get_meshlet_tris_ptr', params: 0, ret: 'i32', value: 512 },
    { name: 'get_descriptors_ptr', params: 0, ret: 'i32', value: 512 },
    { name: 'get_bvh_nodes_ptr', params: 0, ret: 'i32', value: 512 },
    { name: 'get_surface_derivatives_ptr', params: 0, ret: 'i32', value: 512 },
    { name: 'get_quant_verts_len', params: 0, ret: 'i32', value: 0 },
    { name: 'get_meshlet_verts_len', params: 0, ret: 'i32', value: 0 },
    { name: 'get_meshlet_tris_len', params: 0, ret: 'i32', value: 0 },
    { name: 'get_bvh_nodes_len', params: 0, ret: 'i32', value: 0 },
  ]);
  const stubMeshlet = await wasmIso.loadMeshletWasm(nullMeshletBytes);
  const sentinel = new Uint32Array(stubMeshlet.memory.buffer, 0, 4);
  sentinel.set([0xdeadbeef, 0xcafebabe, 0x12345678, 0x87654321]);
  assert.throws(
    () => wasmIso.buildMeshletDagWasm(triMesh),
    (err) => err instanceof RangeError && /exceeds the WASM kernel limit/.test(err.message),
  );
  assert.deepEqual([...sentinel], [0xdeadbeef, 0xcafebabe, 0x12345678, 0x87654321], 'null reserve ptr must never overwrite wasm address 0');

  // 3. #97: stub bvh.wasm whose reserve_indices returns 0 -> RangeError, address 0 untouched!
  const nullBvhBytes = buildStubWasm([
    { name: 'abi_version', params: 0, ret: 'i32', value: WASM_ABI_VERSION },
    { name: 'reserve_positions', params: 1, ret: 'i32', value: 1024 },
    { name: 'reserve_indices', params: 1, ret: 'i32', value: 0 },
    { name: 'build_cwbvh', params: 3, ret: 'i32', value: 0 },
    { name: 'get_header_ptr', params: 0, ret: 'i32', value: 256 },
    { name: 'get_nodes_ptr', params: 0, ret: 'i32', value: 512 },
    { name: 'get_tri_indices_ptr', params: 0, ret: 'i32', value: 512 },
    { name: 'trace_ray_cwbvh', params: 7, ret: 'i32', value: 0 },
    { name: 'get_ray_result_ptr', params: 0, ret: 'i32', value: 512 },
  ]);
  const stubBvh = await wasmIso.loadBvhWasm(nullBvhBytes);
  const bvhSentinel = new Uint32Array(stubBvh.memory.buffer, 0, 4);
  bvhSentinel.set([0x11111111, 0x22222222, 0x33333333, 0x44444444]);
  assert.throws(
    () => wasmIso.buildCwbvhWasm(triMesh),
    (err) => err instanceof RangeError && /exceeds the WASM kernel limit/.test(err.message),
  );
  assert.deepEqual([...bvhSentinel], [0x11111111, 0x22222222, 0x33333333, 0x44444444], 'null reserve_indices ptr must never overwrite wasm address 0');

  // 4. #98: stub meshlet.wasm proves JS slices using exact u32 getters rather than lossy f32 header!
  const exactLenBytes = buildStubWasm([
    { name: 'abi_version', params: 0, ret: 'i32', value: WASM_ABI_VERSION },
    { name: 'reserve_positions', params: 1, ret: 'i32', value: 1024 },
    { name: 'reserve_normals', params: 1, ret: 'i32', value: 0 },
    { name: 'reserve_uvs', params: 1, ret: 'i32', value: 0 },
    { name: 'reserve_indices', params: 1, ret: 'i32', value: 2048 },
    { name: 'reserve_existing_attrs', params: 1, ret: 'i32', value: 0 },
    { name: 'build_meshlet_dag', params: 6, ret: 'i32', value: 1 },
    { name: 'compute_surface_derivatives', params: 3, ret: 'i32', value: 0 },
    { name: 'get_header_ptr', params: 0, ret: 'i32', value: 256 },
    { name: 'get_quant_verts_ptr', params: 0, ret: 'i32', value: 4096 },
    { name: 'get_meshlet_verts_ptr', params: 0, ret: 'i32', value: 5120 },
    { name: 'get_meshlet_tris_ptr', params: 0, ret: 'i32', value: 6144 },
    { name: 'get_descriptors_ptr', params: 0, ret: 'i32', value: 7168 },
    { name: 'get_bvh_nodes_ptr', params: 0, ret: 'i32', value: 8192 },
    { name: 'get_surface_derivatives_ptr', params: 0, ret: 'i32', value: 9216 },
    { name: 'get_quant_verts_len', params: 0, ret: 'i32', value: 28 },   // 7 verts (header says 3)
    { name: 'get_meshlet_verts_len', params: 0, ret: 'i32', value: 9 },  // 9 (header says 3)
    { name: 'get_meshlet_tris_len', params: 0, ret: 'i32', value: 11 },  // 11 (header says 3)
    { name: 'get_bvh_nodes_len', params: 0, ret: 'i32', value: 16 },     // 2 nodes (header says 1)
  ]);
  const exactStub = await wasmIso.loadMeshletWasm(exactLenBytes);
  // Write stale/rounded counts into f32 header[6..9] = [1, 3, 3, 3]
  const hdr = new Float32Array(exactStub.memory.buffer, 256, 16);
  hdr[4] = 1; hdr[6] = 1; hdr[7] = 3; hdr[8] = 3; hdr[9] = 3;
  const dagFromGetters = wasmIso.buildMeshletDagWasm(triMesh);
  assert.equal(dagFromGetters.quantVerts.length, 28, 'must slice quantVerts by exact u32 get_quant_verts_len()');
  assert.equal(dagFromGetters.vertexCount, 7, 'vertexCount must reflect exact u32 getter, not rounded f32 header');
  assert.equal(dagFromGetters.meshletVerts.length, 9, 'must slice meshletVerts by exact u32 get_meshlet_verts_len()');
  assert.equal(dagFromGetters.meshletTris.length, 11, 'must slice meshletTris by exact u32 get_meshlet_tris_len()');
  assert.equal(dagFromGetters.bvhNodes.length, 16, 'must slice bvhNodes by exact u32 get_bvh_nodes_len()');
  assert.equal(dagFromGetters.bvhNodeCount, 2);
});
