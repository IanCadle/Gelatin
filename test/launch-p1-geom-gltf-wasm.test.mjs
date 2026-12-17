// Pre-launch v1.7.1 P0 + P1 Hardening Regression Suite
// Covers defects #2, #13, #14, #15, #16, #17, #18, #23, #26, #90 across WASM, Field, Bake, Meshlet, Geom, and glTF.

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';
import { zstdCompressSync } from 'node:zlib';

import { createScene } from '../src/core/index.mjs';
import { defineMaterial, compileVertexField, buildDisplacedVertexWgsl } from '../src/field/index.mjs';
import { bakeSceneSnapshot, loadSceneSnapshot } from '../src/bake/index.mjs';
import { attachMeshletRuntime, buildMeshletHierarchy, evaluateMeshletCutCPU } from '../src/meshlet/index.mjs';
import { bevelBox, createSpline, sphere, tubeFromCurve, validate, voronoiFracture } from '../src/geom/index.mjs';
import { KTX2_SUPERCOMPRESSION, parseKTX2 } from '../src/gltf/ktx2.mjs';
import { decompressZstd } from '../src/gltf/basisu.mjs';
import { loadGLB } from '../src/gltf/import.mjs';
import { buildMeshletDagWorker, loadMeshletWasm } from '../src/wasm/index.mjs';
import { MESHLET_WASM_WORKER_CODE, createWorkerPool } from '../src/wasm/worker.mjs';

const ROOT = path.resolve(new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1'));

// --- Optional live WGSL (Naga 31.0.1) & GLSL ES 3.00 (glslangValidator) helpers ---

let _nagaBridge = undefined;
async function getNagaValidator() {
  if (_nagaBridge !== undefined) return _nagaBridge;
  try {
    const loaderUrl = pathToFileURL(path.resolve(ROOT, '..', 'gelatin-three-bridge', 'src', 'glsl-bridge-loader.mjs')).href;
    const mod = await import(loaderUrl);
    _nagaBridge = await mod.loadGlslBridge();
  } catch {
    _nagaBridge = null;
  }
  return _nagaBridge;
}

let _hasGlslang = undefined;
function validateGlsl300(glslSrc, stage = 'frag') {
  if (_hasGlslang === false) return { skipped: true };
  const tmp = path.join(os.tmpdir(), `g4_launch_p1_${process.pid}_${Math.random().toString(36).slice(2)}.${stage}`);
  fs.writeFileSync(tmp, glslSrc, 'utf8');
  try {
    execFileSync('glslangValidator', [tmp], { stdio: 'pipe' });
    _hasGlslang = true;
    return { skipped: false, ok: true };
  } catch (err) {
    if (err?.code === 'ENOENT') {
      _hasGlslang = false;
      return { skipped: true };
    }
    const out = `${err?.stdout?.toString?.() ?? ''}\n${err?.stderr?.toString?.() ?? ''}`.trim();
    throw new Error(`glslangValidator failed (${stage}):\n${out}\n---\n${glslSrc}`);
  } finally {
    try { fs.unlinkSync(tmp); } catch { /* ignore */ }
  }
}

function wrapGlslFieldFrag(glslBlock) {
  const clean = glslBlock.replace(/^#version[^\n]*\n/, '');
  const hasU = glslBlock.includes('G4FieldUniforms');
  const mIn = /struct\s+G4FieldInput\s*\{([\s\S]*?)\};/.exec(glslBlock);
  const inBody = mIn ? mIn[1] : '';
  const hasVCol = /\bvCol\b/.test(inBody);
  const hasTan = /\btangent\b/.test(inBody);
  const hasUv1 = /\buv1\b/.test(inBody);
  const hasLocal = /\blocalPos\b/.test(inBody);
  const hasVS = /\bvertexScalar\b/.test(inBody);
  return `#version 300 es
precision highp float;
precision highp int;
${clean}
out vec4 fragOut;
void main() {
  G4FieldInput inp;
  inp.pos = vec3(0.2, 0.3, 0.4);
  inp.normal = vec3(0.0, 1.0, 0.0);
  inp.uv = vec2(0.5, 0.5);
  inp.time = 0.25;
  inp.curvature = 0.0;
  inp.cavity = 1.0;
  inp.thickness = 1.0;
  inp.viewDir = vec3(0.0, 0.0, 1.0);
  inp.cameraPos = vec3(0.0, 0.0, 3.0);
  ${hasVCol ? 'inp.vCol = vec4(1.0);' : ''}
  ${hasTan ? 'inp.tangent = vec4(1.0, 0.0, 0.0, 1.0);' : ''}
  ${hasUv1 ? 'inp.uv1 = vec2(0.5, 0.5);' : ''}
  ${hasLocal ? 'inp.localPos = inp.pos;' : ''}
  ${hasVS ? 'inp.vertexScalar = 0.0;' : ''}
  ${hasU ? 'G4FieldUniforms u = g4_default_vertex_uniforms(); G4MaterialOut m = g4_eval_material(inp, u);' : 'G4MaterialOut m = g4_eval_material(inp);'}
  fragOut = vec4(m.color, 1.0);
}
`;
}

// --- Fake WebGPU device/renderer with real Uint8Array backing buffers ---

function createFakeWebGpuHarness() {
  const prev = {
    GPUShaderStage: globalThis.GPUShaderStage,
    GPUBufferUsage: globalThis.GPUBufferUsage,
    GPUTextureUsage: globalThis.GPUTextureUsage,
  };
  globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
  globalThis.GPUBufferUsage = { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 64, STORAGE: 128, INDIRECT: 256 };
  globalThis.GPUTextureUsage = { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 };

  const computePasses = new Map();
  const renderPasses = new Map();
  const shadowPasses = new Map();
  const buffers = [];
  const bindGroups = [];
  let visProvider = null;

  const device = {
    features: new Set(['shader-f16']),
    limits: { maxStorageBufferBindingSize: 128 * 1024 * 1024, maxBufferSize: 256 * 1024 * 1024 },
    createBuffer(desc) {
      const b = {
        ...desc,
        bytes: new Uint8Array(Math.max(16, desc.size)),
        destroyed: false,
        destroy() { this.destroyed = true; },
      };
      buffers.push(b);
      return b;
    },
    createTexture(desc) {
      const t = { ...desc, destroyed: false, createView(v) { return { tex: t, viewDesc: v }; }, destroy() { this.destroyed = true; } };
      return t;
    },
    createSampler(desc) { return { desc }; },
    createBindGroupLayout(desc) { return { desc }; },
    createPipelineLayout(desc) { return { desc }; },
    createShaderModule(desc) { return { code: desc.code }; },
    createComputePipeline(desc) { return { kind: 'compute', entryPoint: desc.compute.entryPoint }; },
    createRenderPipeline(desc) { return { kind: 'render', desc }; },
    createBindGroup(desc) { const bg = { desc }; bindGroups.push(bg); return bg; },
  };
  const queue = {
    writeBuffer(buf, bufOff, data, dataOff = 0, byteSize = undefined) {
      const src = data instanceof ArrayBuffer
        ? new Uint8Array(data, dataOff, byteSize ?? (data.byteLength - dataOff))
        : new Uint8Array(
            data.buffer,
            data.byteOffset + dataOff * (data.BYTES_PER_ELEMENT ?? 1),
            byteSize != null ? byteSize * (data.BYTES_PER_ELEMENT ?? 1) : (data.byteLength - dataOff * (data.BYTES_PER_ELEMENT ?? 1)),
          );
      buf.bytes.set(src, bufOff);
    },
    writeTexture() {},
  };
  const dummyTex = device.createTexture({ size: [1, 1, 1], format: 'rgba8unorm', usage: 4 });
  const dummyView = dummyTex.createView();
  const renderer = {
    backend: 'webgpu',
    width: 1280,
    height: 720,
    device,
    queue,
    opts: {},
    capabilities() { return { isMobileTbdr: false, isTbdr: false, primitiveIndex: true, visBuffer: true }; },
    getFrameGraphTargets() { return { msaa: 1, hdrFormat: 'rgba16float', depthFormat: 'depth32float' }; },
    getVisBufferContext() {
      return {
        frameBuf: device.createBuffer({ size: 256, usage: 64 }),
        lightsBuf: device.createBuffer({ size: 256, usage: 128 }),
        matBuf: device.createBuffer({ size: 256, usage: 128 }),
        matExtBuf: device.createBuffer({ size: 256, usage: 128 }),
        albedoView: dummyView, normalView: dummyView, ormView: dummyView,
        brdfView: dummyView, envView: dummyView, shadowView: dummyView,
        linSampler: device.createSampler({}), cmpSampler: device.createSampler({}),
        hdrFormat: 'rgba16float', depthFormat: 'depth32float',
      };
    },
    registerVisBufferProvider(p) { visProvider = p; },
    unregisterVisBufferProvider() { visProvider = null; },
    addComputePass(desc) {
      const bgl = device.createBindGroupLayout({ entries: desc.bindGroupLayoutEntries });
      const resources = desc.createResources({ device, queue, bindGroupLayout: bgl, renderer });
      const entry = { ...desc, resources };
      computePasses.set(desc.id, entry);
      return entry;
    },
    addRenderPass(desc) {
      const bgl = device.createBindGroupLayout({ entries: desc.bindGroupLayoutEntries });
      const resources = desc.createResources({ device, queue, bindGroupLayout: bgl, renderer });
      const entry = { ...desc, resources };
      renderPasses.set(desc.id, entry);
      return entry;
    },
    addShadowPass(desc) {
      const bgl = device.createBindGroupLayout({ entries: desc.bindGroupLayoutEntries });
      const resources = desc.createResources({ device, queue, bindGroupLayout: bgl, renderer });
      const entry = { ...desc, resources };
      shadowPasses.set(desc.id, entry);
      return entry;
    },
    addPickPass(desc) {
      const bgl = device.createBindGroupLayout({ entries: desc.bindGroupLayoutEntries });
      desc.createResources({ device, queue, bindGroupLayout: bgl, renderer });
    },
    removeCustomPass(id) {
      for (const m of [computePasses, renderPasses, shadowPasses]) {
        if (m.has(id)) { m.get(id).resources?.destroy?.(); m.delete(id); }
      }
    },
    registerShadowBounds() {},
    unregisterShadowBounds() {},
    sceneMaterial: (i) => ({ slot: i, look: {} }),
    pbrBaker: { albedoView: dummyView, normalView: dummyView, ormView: dummyView, customLayerMap: new Map() },
    requestDepthResolve() {},
    getResolvedDepthView() { return null; },
    getPrevViewProj() { return new Float32Array(16); },
    hasValidPrevDepth() { return false; },
  };
  return {
    renderer,
    buffers,
    bindGroups,
    getVisProvider: () => visProvider,
    restore() {
      globalThis.GPUShaderStage = prev.GPUShaderStage;
      globalThis.GPUBufferUsage = prev.GPUBufferUsage;
      globalThis.GPUTextureUsage = prev.GPUTextureUsage;
    },
  };
}

// --- GLB & KTX2 binary builders for #23 and #90 ---

function buildGlb(jsonObj, binData) {
  const enc = new TextEncoder();
  const jsonRaw = enc.encode(JSON.stringify(jsonObj));
  const jsonPad = (4 - (jsonRaw.byteLength & 3)) & 3;
  const binPad = (4 - (binData.byteLength & 3)) & 3;
  const total = 12 + 8 + jsonRaw.byteLength + jsonPad + 8 + binData.byteLength + binPad;
  const out = new Uint8Array(total);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, 0x46546c67, true);
  dv.setUint32(4, 2, true);
  dv.setUint32(8, total, true);
  dv.setUint32(12, jsonRaw.byteLength + jsonPad, true);
  dv.setUint32(16, 0x4e4f534a, true);
  out.set(jsonRaw, 20);
  out.fill(0x20, 20 + jsonRaw.byteLength, 20 + jsonRaw.byteLength + jsonPad);
  const bOff = 20 + jsonRaw.byteLength + jsonPad;
  dv.setUint32(bOff, binData.byteLength + binPad, true);
  dv.setUint32(bOff + 4, 0x004e4942, true);
  out.set(binData, bOff + 8);
  return out;
}

function wrapKtx2InGlb(ktx2Bytes, name = 'tex') {
  const pos = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
  const nrm = new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]);
  const posBytes = new Uint8Array(pos.buffer);
  const nrmBytes = new Uint8Array(nrm.buffer);
  const ktxOff = posBytes.byteLength + nrmBytes.byteLength;
  const bin = new Uint8Array(ktxOff + ktx2Bytes.byteLength);
  bin.set(posBytes, 0);
  bin.set(nrmBytes, posBytes.byteLength);
  bin.set(ktx2Bytes, ktxOff);
  return buildGlb({
    asset: { version: '2.0' },
    extensionsUsed: ['KHR_texture_basisu'],
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0 }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1 }, material: 0 }] }],
    materials: [{ pbrMetallicRoughness: { baseColorTexture: { index: 0 } } }],
    textures: [{ extensions: { KHR_texture_basisu: { source: 0 } } }],
    images: [{ name, mimeType: 'image/ktx2', bufferView: 2 }],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [0, 0, 0], max: [1, 1, 0] },
      { bufferView: 1, componentType: 5126, count: 3, type: 'VEC3' },
    ],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: posBytes.byteLength },
      { buffer: 0, byteOffset: posBytes.byteLength, byteLength: nrmBytes.byteLength },
      { buffer: 0, byteOffset: ktxOff, byteLength: ktx2Bytes.byteLength },
    ],
    buffers: [{ byteLength: bin.byteLength }],
  }, bin);
}

function makeZstdKtx2({ width, height, vkFormat = 37, zstdPayload, uncompressedByteLength }) {
  const dataOff = 104; // 80 header + 24 level[0]
  const out = new Uint8Array(dataOff + zstdPayload.byteLength);
  const dv = new DataView(out.buffer);
  out.set([0xab, 0x4b, 0x54, 0x58, 0x20, 0x32, 0x30, 0xbb, 0x0d, 0x0a, 0x1a, 0x0a], 0);
  dv.setUint32(12, vkFormat, true);
  dv.setUint32(16, 1, true);
  dv.setUint32(20, width, true);
  dv.setUint32(24, height, true);
  dv.setUint32(36, 1, true); // faceCount
  dv.setUint32(40, 1, true); // levelCount
  dv.setUint32(44, KTX2_SUPERCOMPRESSION.ZSTANDARD, true);
  // level[0]: offset, byteLength, uncompressedByteLength
  dv.setUint32(80, dataOff, true);
  dv.setUint32(88, zstdPayload.byteLength, true);
  dv.setUint32(96, uncompressedByteLength >>> 0, true);
  dv.setUint32(100, Math.floor(uncompressedByteLength / 0x100000000) >>> 0, true);
  out.set(zstdPayload, dataOff);
  return out;
}

function makeRawZstdFrame(payload, claimedFcs = null) {
  // Valid RFC 8878 Zstd frame with single raw block (`lastBlock=1, blockType=0`)
  const hasFcs = claimedFcs != null;
  const fcsBytes = hasFcs ? 4 : 0;
  const hdrLen = 4 + 1 + (hasFcs ? 0 : 1) + fcsBytes;
  const out = new Uint8Array(hdrLen + 3 + payload.byteLength);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, 0xfd2fb528, true);
  let p = 4;
  if (hasFcs) {
    out[p++] = (2 << 6) | (1 << 5); // fcsFlag=2 (4-byte FCS), singleSegment=1
    dv.setUint32(p, claimedFcs >>> 0, true);
    p += 4;
  } else {
    out[p++] = 0; // fcsFlag=0, singleSegment=0
    out[p++] = 0; // window descriptor
  }
  const bh = 1 | (0 << 1) | (payload.byteLength << 3);
  out[p++] = bh & 0xff;
  out[p++] = (bh >>> 8) & 0xff;
  out[p++] = (bh >>> 16) & 0xff;
  out.set(payload, p);
  return out;
}

function makeMinimalBasisLzKtx2(width, height, sliceBytes, endpointCount = 1, selectorCount = 1) {
  // Build minimal valid DFD (ETC1S, colorModel=163) + SGD (1 endpoint, 1 raw selector, empty tables) + level[0]
  const dfd = new Uint8Array(44);
  const dfdDv = new DataView(dfd.buffer);
  dfdDv.setUint32(0, 44, true);
  dfdDv.setUint16(6, 2, true); // versionNumber=2
  dfdDv.setUint16(8, 40, true); // descriptorBlockSize=40 (1 sample)
  dfd[10] = 163; // colorModel = ETC1S
  dfd[12] = 1; // transfer = linear
  dfd[16] = 3; dfd[17] = 3; // 4x4 block
  dfd[20] = 8; // bytesPlane[0] = 8
  dfd[24] = 0; dfd[25] = 63; // sample[0]

  // Minimal valid endpoint bitstream: 4 zero-symbol Huffman tables (14 bits each) + grayscale=1 + 1 endpoint
  // Actually simpler: 0 endpoints is rejected; for 1 endpoint with empty tables (totalSyms=0 -> 14 zero bits * 4 = 56 bits = 7 bytes) + 1 grayscale bit -> 8 bytes of zeros!
  const epBytes = new Uint8Array(8);
  // Minimal valid raw selector bitstream: global=0, hybrid=0, raw=1 (3 bits: 0b100 = 4), followed by 4 bytes of selector = 5 bytes
  const selBytes = new Uint8Array([0x04, 0x00, 0x00, 0x00, 0x00]);
  // Minimal tables: 4 empty Huffman tables (14 zero bits each = 56 bits) + histSize=0 (13 bits) = 69 bits -> 9 bytes of zeros
  const tabBytes = new Uint8Array(9);

  const sgdLen = 20 + 20 + epBytes.byteLength + selBytes.byteLength + tabBytes.byteLength;
  const sgd = new Uint8Array(sgdLen);
  const sgdDv = new DataView(sgd.buffer);
  sgdDv.setUint16(0, endpointCount, true);
  sgdDv.setUint16(2, selectorCount, true);
  sgdDv.setUint32(4, epBytes.byteLength, true);
  sgdDv.setUint32(8, selBytes.byteLength, true);
  sgdDv.setUint32(12, tabBytes.byteLength, true);
  sgdDv.setUint32(16, 0, true);
  // Mip 0 image desc at offset 20: flags=0, rgbOff=0, rgbLen=sliceBytes.byteLength, alphaOff=0, alphaLen=0
  sgdDv.setUint32(20, 0, true);
  sgdDv.setUint32(24, 0, true);
  sgdDv.setUint32(28, sliceBytes.byteLength, true);
  sgdDv.setUint32(32, 0, true);
  sgdDv.setUint32(36, 0, true);
  sgd.set(epBytes, 40);
  sgd.set(selBytes, 40 + epBytes.byteLength);
  sgd.set(tabBytes, 40 + epBytes.byteLength + selBytes.byteLength);

  const dfdOff = 104;
  const sgdOff = dfdOff + dfd.byteLength;
  const lvlOff = sgdOff + sgd.byteLength;
  const out = new Uint8Array(lvlOff + sliceBytes.byteLength);
  const dv = new DataView(out.buffer);
  out.set([0xab, 0x4b, 0x54, 0x58, 0x20, 0x32, 0x30, 0xbb, 0x0d, 0x0a, 0x1a, 0x0a], 0);
  dv.setUint32(12, 0, true); // vkFormat = UNDEFINED
  dv.setUint32(16, 1, true);
  dv.setUint32(20, width, true);
  dv.setUint32(24, height, true);
  dv.setUint32(36, 1, true);
  dv.setUint32(40, 1, true);
  dv.setUint32(44, KTX2_SUPERCOMPRESSION.BASIS_LZ, true);
  dv.setUint32(48, dfdOff, true);
  dv.setUint32(52, dfd.byteLength, true);
  dv.setUint32(64, sgdOff, true);
  dv.setUint32(72, sgd.byteLength, true);
  // Level 0 index
  dv.setUint32(80, lvlOff, true);
  dv.setUint32(88, sliceBytes.byteLength, true);
  dv.setUint32(96, 0, true);
  out.set(dfd, dfdOff);
  out.set(sgd, sgdOff);
  out.set(sliceBytes, lvlOff);
  return out;
}

// ============================================================================
// #2 — Node instantiateKernel catches ENOENT cleanly when !strict && default source
// ============================================================================

test('#2: Node loadAllWasm/loadMeshletWasm catches ENOENT when !opts.strict && source === undefined, returns null + warns', async () => {
  const isolatedUrl = `${pathToFileURL(path.join(ROOT, 'src', 'wasm', 'index.mjs')).href}?enoent_p1=${Date.now()}`;
  const wasmIso = await import(isolatedUrl);
  const missingDirUrl = pathToFileURL(path.join(os.tmpdir(), `gelatin_missing_kernels_${process.pid}_${Date.now()}`) + path.sep).href;

  const warnings = [];
  const origWarn = console.warn;
  console.warn = (...a) => warnings.push(a.join(' '));
  try {
    wasmIso.setWasmBaseUrl(missingDirUrl);
    const all = await wasmIso.loadAllWasm();
    assert.deepEqual(all, { terrain: null, solid: null, spatial: null, meshlet: null, bvh: null });
    assert.ok(warnings.some((w) => w.includes('ENOENT') && w.includes('pure-JS')), `expected ENOENT fallback warning, got: ${warnings.join(' | ')}`);

    // strict: true MUST still reject with ENOENT
    await assert.rejects(() => wasmIso.loadMeshletWasm(undefined, { strict: true }), { code: 'ENOENT' });
    // Explicit source path MUST still reject with ENOENT
    await assert.rejects(() => wasmIso.loadMeshletWasm(path.join(os.tmpdir(), 'definitely-missing-meshlet.wasm')), { code: 'ENOENT' });
  } finally {
    wasmIso.setWasmBaseUrl(null);
    console.warn = origWarn;
  }
});

// ============================================================================
// #26 — MESHLET_WASM_WORKER_CODE calls reserve_* BEFORE reading memory.buffer
// ============================================================================

test('#26: MESHLET_WASM_WORKER_CODE stages after reserve_* memory.grow without detached ArrayBuffer & rejects null ptr', async () => {
  assert.equal(
    /new\s+(?:Float32Array|Uint32Array)\(\s*a\.memory\.buffer\s*,\s*a\.reserve_/.test(MESHLET_WASM_WORKER_CODE),
    false,
    'MESHLET_WASM_WORKER_CODE must never capture a.memory.buffer before calling a.reserve_*()',
  );

  // Build a real in-process fake workerFactory that runs the exact MESHLET_WASM_WORKER_CODE string
  const makeFakeWorkerFactory = (overrideInstantiate = null) => () => {
    const selfScope = {
      onmessage: null,
      postMessage(data) {
        queueMicrotask(() => worker.onmessage?.({ data }));
      },
    };
    const fakeWebAssembly = overrideInstantiate
      ? { instantiate: overrideInstantiate }
      : WebAssembly;
    const runner = new Function('self', 'WebAssembly', MESHLET_WASM_WORKER_CODE);
    runner(selfScope, fakeWebAssembly);
    const worker = {
      onmessage: null,
      onerror: null,
      postMessage(data) {
        Promise.resolve(selfScope.onmessage?.({ data })).catch((err) => {
          worker.onerror?.({ message: err?.message ?? String(err) });
        });
      },
      terminate() {},
    };
    return { worker, terminate: () => worker.terminate() };
  };

  // 1. Real meshlet.wasm module: fresh instance starts with bump_end=0 so 1st task AND larger 2nd task BOTH call memory.grow!
  const loaded = await loadMeshletWasm();
  if (loaded) {
    const pool = createWorkerPool(MESHLET_WASM_WORKER_CODE, {
      maxWorkers: 1,
      workerFactory: makeFakeWorkerFactory(),
    });
    try {
      const small = sphere(1.0, 16, 12);
      const dag1 = await buildMeshletDagWorker(small, { pool, maxVerts: 64, maxTris: 124 });
      assert.equal(dag1.backend, 'wasm-worker');
      assert.ok(dag1.clusterCount >= 2, `expected >= 2 clusters, got ${dag1.clusterCount}`);

      const bigger = sphere(1.5, 48, 36); // forces a second memory.grow on the same persistent worker!
      const dag2 = await buildMeshletDagWorker(bigger, { pool, maxVerts: 64, maxTris: 124 });
      assert.equal(dag2.backend, 'wasm-worker');
      assert.ok(dag2.clusterCount > dag1.clusterCount);
    } finally {
      pool.dispose();
    }
  }

  // 2. Stub WASM kernel that explicitly calls memory.grow() inside EVERY reserve_* call
  let growCount = 0;
  const stubInstantiate = async () => {
    const mem = new WebAssembly.Memory({ initial: 1 });
    let bump = 1024;
    const alloc = (bytes) => {
      mem.grow(1); // detaches previous mem.buffer every single time!
      growCount++;
      const ptr = bump;
      bump += Math.max(16, (bytes + 15) & ~15);
      return ptr;
    };
    const exports = {
      memory: mem,
      reserve_positions: (n) => alloc(n * 4),
      reserve_normals: (n) => (n ? alloc(n * 4) : 0),
      reserve_uvs: (n) => (n ? alloc(n * 4) : 0),
      reserve_indices: (n) => alloc(n * 4),
      set_target_reduction: () => {},
      build_meshlet_dag: () => 1,
      get_header_ptr: () => {
        const ptr = bump;
        const h = new Float32Array(mem.buffer, ptr, 16);
        h[3] = 1; h[4] = 1; h[5] = 1; h[6] = 1; h[7] = 3; h[8] = 3; h[9] = 1; h[10] = 1; h[12] = 1; h[13] = 1;
        return ptr;
      },
      get_quant_verts_ptr: () => bump + 64,
      get_meshlet_verts_ptr: () => bump + 128,
      get_meshlet_tris_ptr: () => bump + 192,
      get_descriptors_ptr: () => bump + 256,
      get_bvh_nodes_ptr: () => bump + 512,
    };
    return { exports };
  };
  const stubPool = createWorkerPool(MESHLET_WASM_WORKER_CODE, {
    maxWorkers: 1,
    workerFactory: makeFakeWorkerFactory(stubInstantiate),
  });
  try {
    const res = await stubPool.submit({
      module: {},
      positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
      normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
      uvs: new Float32Array([0, 0, 1, 0, 0, 1]),
      indices: new Uint32Array([0, 1, 2]),
      maxVerts: 64, maxTris: 124, coneWeight: 0.5, attrWeight: 0.5, targetReduction: 0.5,
    });
    assert.equal(res.ok, true);
    assert.equal(growCount, 4, 'all 4 reserve_* calls must grow memory cleanly without detached ArrayBuffer');
  } finally {
    stubPool.dispose();
  }

  // 3. Null pointer from reserve_positions must throw cleanly instead of writing to address 0
  const nullPool = createWorkerPool(MESHLET_WASM_WORKER_CODE, {
    maxWorkers: 1,
    workerFactory: makeFakeWorkerFactory(async () => ({
      exports: {
        memory: new WebAssembly.Memory({ initial: 1 }),
        reserve_positions: () => 0,
        reserve_normals: () => 0,
        reserve_uvs: () => 0,
        reserve_indices: () => 0,
      },
    })),
  });
  try {
    await assert.rejects(
      () => nullPool.submit({
        module: {},
        positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
        normals: null, uvs: null, indices: new Uint32Array([0, 1, 2]),
        maxVerts: 64, maxTris: 124, coneWeight: 0.5, attrWeight: 0.5, targetReduction: 0.5,
      }),
      /reserve failed/i,
    );
  } finally {
    nullPool.dispose();
  }
});

// ============================================================================
// #13 — ElseIf chains emit valid WGSL & GLSL (Naga + glslangValidator + CPU)
// ============================================================================

test('#13: ElseIf chains lower into nested else { <cond decls>; if (...) } and pass Naga WGSL & glslangValidator GLSL', async () => {
  const mat = defineMaterial((f) => {
    const v0 = f.Var(0.0);
    f.If(f.pos.x.gt(0.5), () => {
      v0.assign(1.0);
    }).ElseIf(f.pos.y.mul(2.0).gt(0.5), () => {
      v0.assign(2.0);
    }).ElseIf(f.pos.z.add(f.pos.x).lt(-0.5), () => {
      v0.assign(2.5);
    }).Else(() => {
      v0.assign(3.0);
    });
    return {
      color: f.vec3(v0, v0, v0),
      roughness: 0.4,
    };
  });

  // Verify no invalid `} <decl> else if` pattern exists
  assert.equal(/\belse\s+if\b/.test(mat.fieldGraph.wgsl), false, 'WGSL should lower ElseIf into nested else { if }');
  assert.equal(/\belse\s+if\b/.test(mat.fieldGraph.glsl), false, 'GLSL should lower ElseIf into nested else { if }');

  // Verify CPU semantics across all 4 branches
  assert.deepEqual(mat.fieldGraph.cpu({ pos: [0.8, 0, 0] }).color, [1, 1, 1]);
  assert.deepEqual(mat.fieldGraph.cpu({ pos: [0.1, 0.4, 0] }).color, [2, 2, 2]);
  assert.deepEqual(mat.fieldGraph.cpu({ pos: [-0.2, 0.1, -0.5] }).color, [2.5, 2.5, 2.5]);
  assert.deepEqual(mat.fieldGraph.cpu({ pos: [0.1, 0.1, 0.2] }).color, [3, 3, 3]);

  // Also test displaced vertex + ElseIf chain
  const vtxMat = defineMaterial((f) => {
    const h = f.Var(0.0);
    f.If(f.pos.x.gt(0.5), () => {
      h.assign(0.2);
    }).ElseIf(f.sin(f.pos.y.mul(3.0)).gt(0.1), () => {
      h.assign(0.1);
    }).Else(() => {
      h.assign(0.02);
    });
    return {
      positionOffset: f.normal.mul(h),
      color: f.vec3(h.mul(4.0), 0.3, 0.5),
    };
  });

  // Validate both materials with Rust Naga 31.0.1 if gelatin-three-bridge is present
  const naga = await getNagaValidator();
  if (naga) {
    const r1 = naga.validateWgsl(mat.fieldGraph.wgsl);
    assert.equal(r1.ok, true, `Naga rejected ElseIf surface WGSL: ${r1.error}\n${mat.fieldGraph.wgsl}`);
    const displacedWgsl = buildDisplacedVertexWgsl(vtxMat.fieldGraph.vertexCompiled, { pass: 'pbr' });
    const r2 = naga.validateWgsl(displacedWgsl);
    assert.equal(r2.ok, true, `Naga rejected ElseIf displaced WGSL: ${r2.error}\n${displacedWgsl}`);
  }

  // Validate both GLSL ES 3.00 shaders with glslangValidator (if installed)
  validateGlsl300(wrapGlslFieldFrag(mat.fieldGraph.glsl), 'frag');
  validateGlsl300(wrapGlslFieldFrag(vtxMat.fieldGraph.glsl), 'frag');
});

// ============================================================================
// #14 — Vertex-stage statement pruning & surface-only input guard
// ============================================================================

test('#14: vertex stage prunes surface-only statements (cavity/curvature/thickness/viewDir/cameraPos) and rejects them in positionOffset/vertexNormal', async () => {
  // 1. Surface-only Var/If reading all 5 surface-only inputs MUST compile cleanly alongside positionOffset
  const mat = defineMaterial((f) => {
    const dirt = f.Var(0.0);
    f.If(f.cavity.lt(0.5), () => {
      dirt.assign(f.curvature.add(f.thickness).add(f.viewDir.y).add(f.cameraPos.z));
    });
    const wave = f.Var(0.0);
    wave.assign(f.sin(f.pos.x.add(f.time)).mul(0.05));
    return {
      positionOffset: f.normal.mul(wave),
      color: f.mix(f.vec3(0.8, 0.8, 0.8), f.vec3(0.2, 0.1, 0.1), dirt.saturate()),
    };
  });

  const vtxWgsl = mat.fieldGraph.wgslVertex;
  for (const bad of ['inp.cavity', 'inp.curvature', 'inp.thickness', 'inp.viewDir', 'inp.cameraPos']) {
    assert.equal(vtxWgsl.includes(bad), false, `vertex WGSL must not reference ${bad}`);
  }
  // Surface evaluation still works with real cavity input
  const sLow = mat.fieldGraph.evalSurfaceCpu({ pos: [0, 0, 0], cavity: 0.2, curvature: 0.5, thickness: 0.5, viewDir: [0, 0, 1], cameraPos: [0, 0, 0] });
  const sHigh = mat.fieldGraph.evalSurfaceCpu({ pos: [0, 0, 0], cavity: 0.9, curvature: 0.5, thickness: 0.5, viewDir: [0, 0, 1], cameraPos: [0, 0, 0] });
  assert.ok(sLow.color[0] < sHigh.color[0], 'surface stage must still execute pruned surface Var/If');

  const naga = await getNagaValidator();
  if (naga) {
    const r1 = naga.validateWgsl(mat.fieldGraph.wgsl);
    assert.equal(r1.ok, true, `Naga rejected mixed vertex+surface WGSL: ${r1.error}\n${mat.fieldGraph.wgsl}`);
    const disp = buildDisplacedVertexWgsl(mat.fieldGraph.vertexCompiled, { pass: 'pbr' });
    const r2 = naga.validateWgsl(disp);
    assert.equal(r2.ok, true, `Naga rejected displaced WGSL: ${r2.error}\n${disp}`);
  }
  validateGlsl300(wrapGlslFieldFrag(mat.fieldGraph.glsl), 'frag');

  // 2. Direct use of each surface-only input in positionOffset MUST throw a clear TypeError naming the input
  for (const name of ['cavity', 'curvature', 'thickness']) {
    assert.throws(
      () => defineMaterial((f) => ({ positionOffset: f.normal.mul(f[name].mul(0.01)), color: [0.5, 0.5, 0.5] })),
      new RegExp(`surface-only input '${name}'`, 'i'),
    );
  }
  for (const name of ['viewDir', 'cameraPos']) {
    assert.throws(
      () => compileVertexField((f) => ({ positionOffset: f[name].mul(0.01) })),
      new RegExp(`surface-only input '${name}'`, 'i'),
    );
  }

  // 3. Transitive use via Var / If condition feeding positionOffset MUST also throw naming the input
  assert.throws(
    () => defineMaterial((f) => {
      const amp = f.Var(0.0);
      f.If(f.cavity.lt(0.5), () => amp.assign(0.02));
      return { positionOffset: f.normal.mul(amp), color: [0.5, 0.5, 0.5] };
    }),
    /surface-only input 'cavity'/i,
  );
});

// ============================================================================
// #15 — loadSceneSnapshot().clodAssets hydrates full MeshletAsset objects
// ============================================================================

test('#15: bakeSceneSnapshot -> loadSceneSnapshot -> attachMeshletRuntime & evaluateMeshletCutCPU work end-to-end on fake GPU', async () => {
  const sc = createScene('studio');
  sc.add('hero', sphere(1.0, 32, 24), { id: 'm0', color: '#cc5533', roughness: 0.4 });
  const baked = await bakeSceneSnapshot(sc, { meshlets: true, includeGeometry: false });
  const snap = await loadSceneSnapshot(baked.bytes);

  assert.equal(snap.clodAssets.length, 1);
  const a0 = snap.clodAssets[0];
  assert.equal(a0.isClodDag, true);
  assert.ok(a0.quantized && a0.quantized.quantVerts instanceof Uint32Array);
  assert.equal(a0.quantized.quantVerts.buffer, baked.bytes.buffer, 'hydrated quantized view must remain zero-copy');
  assert.ok(a0.clodDescriptors instanceof Uint32Array && a0.clodDescriptors.length > 0);
  assert.ok(a0.stats.totalMeshlets > 0 && a0.stats.lod0Tris > 0);
  assert.ok(a0.bounds && Array.isArray(a0.bounds.center) && a0.bounds.radius > 0);
  assert.ok(Array.isArray(a0.lodRanges) && a0.lodRanges.length >= 1);

  // CPU LOD cut works directly on snap.clodAssets
  const cut = evaluateMeshletCutCPU(snap.clodAssets, [{ pos: [0, 0, 0] }], { eye: [0, 0, 4], target: [0, 0, 0], fov: 48 });
  assert.ok(cut.visibleTriangles > 0, `expected visible triangles > 0, got ${cut.visibleTriangles}`);

  // attachMeshletRuntime works directly on snap.clodAssets with fake WebGPU renderer
  const harness = createFakeWebGpuHarness();
  try {
    const rt = attachMeshletRuntime(harness.renderer, {
      assets: snap.clodAssets,
      instances: [{ id: 'hero_inst', assetIndex: 0, pos: [0, 0, 0] }],
    });
    assert.equal(rt.attached, true);
    assert.equal(rt.totalClusters, a0.stats.totalMeshlets);
    rt.dispose();
  } finally {
    harness.restore();
  }
});

// ============================================================================
// #16 — VisBuffer own materials survive updateInstances() growth AND shrink
// ============================================================================

test('#16: VisBuffer dynSlab own-material bytes are preserved after updateInstances() grows and shrinks instance count', async () => {
  const asset = buildMeshletHierarchy(sphere(1.0, 24, 18), { maxLodLevels: 3 });
  const harness = createFakeWebGpuHarness();
  try {
    const rt = attachMeshletRuntime(harness.renderer, {
      assets: [asset],
      visBuffer: true,
      materials: [{ color: '#ff2200', roughness: 0.3, metallic: 0.7 }],
      instances: [{ pos: [0, 0, 0], materialIndex: 0 }],
    });
    await rt.whenTexturesReady();

    const vis = harness.getVisProvider();
    assert.ok(vis, 'VisBuffer provider must be registered');
    const readOwnMat = () => {
      vis.prepare({ width: 1280, height: 720 });
      const enc = {
        beginRenderPass() { return { setPipeline() {}, setBindGroup() {}, draw() {}, drawIndirect() {}, end() {} }; },
        beginComputePass() { return { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }; },
        copyBufferToBuffer() {},
      };
      // Trigger resolve bind group creation so we read the exact dynSlab & uniformBuf bound to the VisBuffer resolve shader!
      const colorView = harness.renderer.device.createTexture({ size: [1280, 720, 1], format: 'rgba16float', usage: 16 }).createView();
      const depthView = harness.renderer.device.createTexture({ size: [1280, 720, 1], format: 'depth32float', usage: 16 }).createView();
      vis.resolveShading(enc, { colorView, depthView, mainSceneBindGroup: {}, width: 1280, height: 720 });
      // Find the VisBuffer resolve bind group (binding 0 = uniformBuf, binding 2 = dynSlab, 8 entries)
      let resBg = null;
      for (let i = harness.bindGroups.length - 1; i >= 0; i--) {
        const entries = harness.bindGroups[i].desc?.entries ?? [];
        if (entries.length === 8 && entries[0]?.resource?.buffer && entries[2]?.resource?.buffer) {
          resBg = entries;
          break;
        }
      }
      assert.ok(resBg, 'expected VisBuffer resolve bind group');
      const uBuf = resBg[0].resource.buffer;
      const dynSlab = resBg[2].resource.buffer;
      const matWordOff = new Uint32Array(uBuf.bytes.buffer, uBuf.bytes.byteOffset, 16)[7];
      const off = matWordOff * 4;
      assert.ok(off + 160 <= dynSlab.bytes.byteLength, `matByteOff=${off} out of dynSlab (${dynSlab.bytes.byteLength})`);
      return new Float32Array(dynSlab.bytes.buffer, dynSlab.bytes.byteOffset + off, 40).slice();
    };

    const initialMat = readOwnMat();
    assert.ok(initialMat[0] > 0.8 && initialMat[1] < 0.05, `initial own material albedo must be red, got [${initialMat.slice(0, 3)}]`);

    // Grow instance count 1 -> 4 (recreates dynSlab and shifts matByteOff!)
    rt.updateInstances([
      { pos: [-3, 0, 0], materialIndex: 0 },
      { pos: [-1, 0, 0], materialIndex: 0 },
      { pos: [1, 0, 0], materialIndex: 0 },
      { pos: [3, 0, 0], materialIndex: 0 },
    ]);
    const afterGrow = readOwnMat();
    assert.deepEqual(Array.from(afterGrow), Array.from(initialMat), 'own-material bytes must survive dynSlab recreation on growth');

    // Shrink instance count 4 -> 1 (dynSlab reused without recreation, matByteOff shifts!)
    rt.updateInstances([{ pos: [0, 0, 0], materialIndex: 0 }]);
    const afterShrink = readOwnMat();
    assert.deepEqual(Array.from(afterShrink), Array.from(initialMat), 'own-material bytes must survive matByteOff shift on shrink');

    rt.dispose();
  } finally {
    harness.restore();
  }
});

// ============================================================================
// #17 — tubeFromCurve / spline.toTube emits outward CCW winding
// ============================================================================

test('#17: tubeFromCurve & spline.toTube() have outward CCW winding (positive signed volume, invertedNormals === 0)', () => {
  // 1. Closed circular loop -> torus-like closed tube with positive analytical signed volume
  const R = 1.5, r = 0.25;
  const ringPts = [];
  for (let i = 0; i < 16; i++) {
    const a = (i / 16) * Math.PI * 2;
    ringPts.push([Math.cos(a) * R, 0, Math.sin(a) * R]);
  }
  const closedTube = createSpline({ points: ringPts, closed: true }).toTube({ radius: r, tubularSegments: 48, radialSegments: 16 });
  const P = closedTube.positions, I = closedTube.indices;
  let vol6 = 0;
  for (let t = 0; t < I.length; t += 3) {
    const a = I[t] * 3, b = I[t + 1] * 3, c = I[t + 2] * 3;
    vol6 += P[a] * (P[b + 1] * P[c + 2] - P[b + 2] * P[c + 1])
      + P[a + 1] * (P[b + 2] * P[c] - P[b] * P[c + 2])
      + P[a + 2] * (P[b] * P[c + 1] - P[b + 1] * P[c]);
  }
  const signedVol = vol6 / 6;
  const expectedVol = 2 * Math.PI * Math.PI * R * r * r;
  assert.ok(signedVol > 0, `closed tube signed volume must be positive (outward), got ${signedVol}`);
  assert.ok(Math.abs(signedVol - expectedVol) / expectedVol < 0.08, `signed volume ${signedVol} far from torus ${expectedVol}`);
  const vClosed = validate(closedTube);
  assert.equal(vClosed.stats.invertedNormals, 0);
  assert.equal(vClosed.valid, true);

  // 2. Open 3D S-curve tube
  const openTube = tubeFromCurve(createSpline({ points: [[0, 0, 0], [1, 1, 0], [2, 0, 1], [3, 1, 1]] }), { radius: 0.12 });
  const vOpen = validate(openTube);
  assert.equal(vOpen.stats.invertedNormals, 0);
  assert.equal(vOpen.valid, true);
});

// ============================================================================
// #18 — voronoiFracture runtime & types contract (MeshData[], minVolume, gap, creaseAngleDeg)
// ============================================================================

test('#18: voronoiFracture returns MeshData[], accepts minVolume/gap/creaseAngleDeg, filters small shards, and matches types/geom.d.ts', () => {
  const cube = bevelBox(1, 1, 1, 0);
  const allShards = voronoiFracture(cube, 8, { seed: 42, gap: 0.01, creaseAngleDeg: 35, minVolume: 0 });
  assert.equal(allShards.length, 8);
  for (const m of allShards) {
    assert.ok(m.positions instanceof Float32Array && m.indices instanceof Uint32Array);
    assert.ok(m.bounds && m.bounds.size);
  }

  // minVolume filters out shards smaller than threshold
  const shardVol = (m) => {
    const P = m.positions, I = m.indices;
    let v6 = 0;
    for (let i = 0; i < I.length; i += 3) {
      const a = I[i] * 3, b = I[i + 1] * 3, c = I[i + 2] * 3;
      v6 += P[a] * (P[b + 1] * P[c + 2] - P[b + 2] * P[c + 1])
        + P[a + 1] * (P[b + 2] * P[c] - P[b] * P[c + 2])
        + P[a + 2] * (P[b] * P[c + 1] - P[b + 1] * P[c]);
    }
    return Math.abs(v6) / 6;
  };
  const vols = allShards.map(shardVol).sort((a, b) => a - b);
  const cutoff = (vols[2] + vols[3]) * 0.5;
  const kept = voronoiFracture(cube, 8, { seed: 42, gap: 0.01, creaseAngleDeg: 35, minVolume: cutoff });
  assert.ok(kept.length < allShards.length && kept.length >= 1, `minVolume should filter smaller shards (${kept.length} vs ${allShards.length})`);
  for (const m of kept) {
    assert.ok(shardVol(m) >= cutoff - 1e-6);
  }

  // Verify types/geom.d.ts aligns with runtime
  const dts = fs.readFileSync(path.join(ROOT, 'types', 'geom.d.ts'), 'utf8');
  assert.match(dts, /export\s+declare\s+function\s+voronoiFracture\([^)]*\):\s*MeshData\[\]/);
  assert.match(dts, /interface\s+VoronoiFractureOptions\s*\{[\s\S]*gap\?:\s*number[\s\S]*creaseAngleDeg\?:\s*number/);
});

// ============================================================================
// #23 — KTX2 Zstd fcs-bomb rejection, exact slicing & maxDecodedBytes charging
// ============================================================================

test('#23: KTX2 Zstd rejects fcs-bomb & mismatched uncompressedByteLength, slices exact output, and charges maxDecodedBytes', async () => {
  // 1. 4x4 RGBA8 KTX2 claiming uncompressedByteLength = 1 GiB + Zstd header fcs = 1 GiB with 64-byte raw block
  const payload64 = new Uint8Array(64).fill(0xaa);
  const fcsBombFrame = makeRawZstdFrame(payload64, 1024 * 1024 * 1024);
  const bombKtx2 = makeZstdKtx2({
    width: 4,
    height: 4,
    vkFormat: 37,
    zstdPayload: fcsBombFrame,
    uncompressedByteLength: 1024 * 1024 * 1024,
  });
  const bombGlb = wrapKtx2InGlb(bombKtx2, 'fcs_bomb');

  const t0 = performance.now();
  await assert.rejects(() => parseKTX2(bombKtx2), /uncompressedByteLength|expected 64/i);
  await assert.rejects(() => loadGLB(bombGlb, { maxDecodedBytes: 1_000_000 }), /uncompressedByteLength|expected 64|limit/i);
  assert.ok(performance.now() - t0 < 250, 'fcs-bomb must fail immediately without allocating 1 GiB');

  // 2. Direct decompressZstd on mismatched fcs-bomb rejects cleanly without preallocating fcs
  await assert.rejects(() => decompressZstd(makeRawZstdFrame(payload64, 256 * 1024), 512 * 1024), /mismatch/i);

  // 3. Valid Zstd frame with unknown FCS returns exact-length backing buffer (zero pinned slack)
  const noFcsFrame = makeRawZstdFrame(payload64, null);
  const exact = await decompressZstd(noFcsFrame, 65536);
  assert.equal(exact.byteLength, 64);
  assert.equal(exact.buffer.byteLength, 64, 'returned Uint8Array must not pin an oversized backing buffer');
  assert.deepEqual(exact, payload64);

  // 4. Legitimate 256x256 Zstd KTX2 inside GLB is charged against opts.maxDecodedBytes
  const px256 = new Uint8Array(256 * 256 * 4).fill(128);
  const z256 = new Uint8Array(zstdCompressSync(px256));
  const ktx256 = makeZstdKtx2({ width: 256, height: 256, vkFormat: 37, zstdPayload: z256, uncompressedByteLength: px256.byteLength });
  const glb256 = wrapKtx2InGlb(ktx256, 'zstd_256');
  await assert.rejects(() => loadGLB(glb256, { maxDecodedBytes: 100_000 }), /limit|maxDecodedBytes/i);
  const okLoaded = await loadGLB(glb256, { maxDecodedBytes: 2_000_000 });
  assert.equal(okLoaded.textures[0].rgba.byteLength, 256 * 256 * 4);
});

// ============================================================================
// #90 — BasisLZ/ETC1S validates slice length & charges maxDecodedBytes BEFORE allocating
// ============================================================================

test('#90: BasisLZ/ETC1S rejects empty-slice & huge 8192x8192 bombs BEFORE allocating width*height*4', async () => {
  // 1. 8192x8192 BasisLZ KTX2 with 0-byte slice inside a tiny GLB
  const emptySliceKtx = makeMinimalBasisLzKtx2(8192, 8192, new Uint8Array(0));
  const emptySliceGlb = wrapKtx2InGlb(emptySliceKtx, 'empty_slice_8k');
  const t0 = performance.now();
  await assert.rejects(() => parseKTX2(emptySliceKtx), /empty|out of bounds|too small/i);
  await assert.rejects(() => loadGLB(emptySliceGlb, { maxDecodedBytes: 1_000_000 }), /empty|out of bounds|too small|limit/i);
  assert.ok(performance.now() - t0 < 250, 'empty-slice 8192x8192 BasisLZ must fail immediately without 256 MiB alloc');

  // 2. 8192x8192 BasisLZ KTX2 with non-empty 1-byte slice still blocked by maxDecodedBytes BEFORE allocating 256 MiB!
  const tinySliceKtx = makeMinimalBasisLzKtx2(8192, 8192, new Uint8Array([0]));
  const tinySliceGlb = wrapKtx2InGlb(tinySliceKtx, 'tiny_slice_8k');
  const t1 = performance.now();
  await assert.rejects(() => loadGLB(tinySliceGlb, { maxDecodedBytes: 1_000_000 }), /limit|maxDecodedBytes|too small/i);
  await assert.rejects(() => parseKTX2(tinySliceKtx, { maxDecodedBytes: 1_000_000 }), /maxDecodedBytes|too small/i);
  assert.ok(performance.now() - t1 < 250, '1-byte-slice 8192x8192 BasisLZ must fail immediately without 256 MiB alloc');
});
