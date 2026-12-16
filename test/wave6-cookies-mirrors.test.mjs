// Wave 6 Lane 6B — Behavioral, Mathematical, Fake-GPU & Live Rust Naga 31.0.1 WGSL Validation Suite
// Covers: B4 IESNA LM-63 + Light Cookies (@group(3)), B5 Gimbal-Lock-Free Planar Mirrors,
// B3 UV2 Lightmap Shader Injection, B2 Camera/Light/Shadow/Pick/Bundle LayerMask & renderOrder,
// B1 External Texture Spec & capabilities().externalTextures === true, Pipelines 21-bit keys, and TDR recovery.
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

import { normalizeLight } from '../src/core/light.mjs';
import { hasLightExt, MAX_LOCAL_SHADOWS, packLights } from '../src/gpu/light-pack.mjs';
import {
  float32ToFloat16,
  injectLightExtWgsl,
  LIGHT_EXT_FLAGS,
  LIGHT_EXT_STRIDE_FLOATS,
  LightCookieSystem,
  parseIesProfile,
} from '../src/gpu/light-cookies.mjs';
import {
  buildMirrorPlaneMesh,
  computeReflectedCamera,
  createPlanarMirrorFieldGraph,
  PLANAR_MIRROR_FIELD_WGSL,
} from '../src/gpu/planar-mirror.mjs';
import { injectClipWgsl, traitBits } from '../src/gpu/pbr-include.mjs';
import { PBR_DIRECT_MESH_WGSL, PBR_MESH_WGSL } from '../src/gpu/shaders-core.mjs';
import {
  buildCustomFieldPbrWgsl,
  buildExternalTextureBindingsWgsl,
  buildFieldGroup2,
  normalizeExtTextureSpecs,
  PBR_MESH_SKINNED_WGSL,
  PBR_MRT_WGSL,
  PBR_SCATTER_WGSL,
  withLiveUniforms,
} from '../src/gpu/extra-shaders.mjs';
import { patchCrowdSkinWgsl, Pipelines } from '../src/gpu/pipelines.mjs';
import { injectLightmapWgsl } from '../src/gpu/renderer-ops.mjs';
import { buildMrtAovWgsl } from '../src/gpu/cubemap-probes.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';

function installGpuGlobals() {
  globalThis.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
  globalThis.GPUTextureUsage ??= { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 };
  globalThis.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
  globalThis.GPUMapMode ??= { READ: 1, WRITE: 2 };
  globalThis.GPUColorWrite ??= { RED: 1, GREEN: 2, BLUE: 4, ALPHA: 8, ALL: 15 };
}

function makeFakeDevice() {
  installGpuGlobals();
  let lostResolve = null;
  const lost = new Promise((r) => { lostResolve = r; });
  const log = {
    textures: [],
    buffers: [],
    bindGroupLayouts: [],
    pipelineLayouts: [],
    bindGroups: [],
    shaderModules: [],
    renderPipelines: [],
    computePipelines: [],
    writes: [],
    texWrites: [],
    texCopies: [],
    usageHazards: [],
    draws: [],
    boundGroups: [],
    importExternalCalls: [],
  };

  const makeView = (tex, desc = {}) => ({ __viewOf: tex, ...desc });
  const makeTexture = (desc = {}) => {
    const size = Array.isArray(desc.size)
      ? [desc.size[0] ?? 1, desc.size[1] ?? 1, desc.size[2] ?? 1]
      : [desc.size?.width ?? 1, desc.size?.height ?? 1, desc.size?.depthOrArrayLayers ?? 1];
    const t = {
      label: desc.label ?? '',
      width: size[0],
      height: size[1],
      depthOrArrayLayers: size[2],
      format: desc.format ?? 'rgba8unorm',
      mipLevelCount: desc.mipLevelCount ?? 1,
      sampleCount: desc.sampleCount ?? 1,
      usage: desc.usage ?? 0,
      destroyed: false,
      createView(vd = {}) { return makeView(t, vd); },
      destroy() { t.destroyed = true; },
    };
    log.textures.push(t);
    return t;
  };
  const makeBuffer = (desc = {}) => {
    const b = {
      label: desc.label ?? '',
      size: desc.size ?? 4,
      usage: desc.usage ?? 0,
      data: new Uint8Array(desc.size ?? 4),
      destroyed: false,
      async mapAsync() {},
      getMappedRange(off = 0, sz = b.size) { return b.data.buffer.slice(off, off + sz); },
      unmap() {},
      destroy() { b.destroyed = true; },
    };
    log.buffers.push(b);
    return b;
  };

  const makePass = (kind, desc = {}) => {
    const rec = { kind, label: desc.label ?? '', bindGroups: [], draws: [], bundles: [], pipeline: null };
    const passAttachTex = new Set();
    for (const a of desc.colorAttachments ?? []) {
      if (a?.view?.__viewOf) passAttachTex.add(a.view.__viewOf);
      if (a?.resolveTarget?.__viewOf) passAttachTex.add(a.resolveTarget.__viewOf);
    }
    if (desc.depthStencilAttachment?.view?.__viewOf) passAttachTex.add(desc.depthStencilAttachment.view.__viewOf);
    const checkBindHazard = (slot, bg, where) => {
      if (!passAttachTex.size || !bg?.entries) return;
      for (const e of bg.entries) {
        const tex = e?.resource?.__viewOf;
        if (tex && passAttachTex.has(tex)) {
          const msg = `Dawn TextureBinding|RenderAttachment hazard in ${where} slot=${slot} tex="${tex.label}"`;
          log.usageHazards.push(msg);
          throw new Error(msg);
        }
      }
    };
    const api = {
      setPipeline(p) { rec.pipeline = p; },
      setBindGroup(slot, bg) {
        checkBindHazard(slot, bg, rec.label || kind);
        rec.bindGroups.push([slot, bg]);
        log.boundGroups.push({ label: rec.label, slot, bg });
      },
      setVertexBuffer() {},
      setIndexBuffer() {},
      setViewport() {},
      setScissorRect() {},
      setStencilReference() {},
      draw(vc, ic = 1) { rec.draws.push({ type: 'draw', vc, ic }); log.draws.push({ label: rec.label, type: 'draw', vc, ic }); },
      drawIndexed(ic, inst = 1, firstIdx = 0, baseV = 0, firstInst = 0) {
        const d = { label: rec.label, type: 'drawIndexed', ic, inst, firstIdx, baseV, firstInst, bindGroups: [...rec.bindGroups] };
        rec.draws.push(d);
        log.draws.push(d);
      },
      drawIndexedIndirect() { rec.draws.push({ type: 'drawIndexedIndirect' }); },
      dispatchWorkgroups() {},
      executeBundles(list) {
        rec.bundles.push(...list);
        for (const b of list) {
          for (const [slot, bg] of b._bgs ?? []) checkBindHazard(slot, bg, `${rec.label}::bundle(${b.label})`);
          for (const d of b._draws ?? []) log.draws.push({ ...d, label: `${rec.label}::bundle(${b.label})` });
        }
      },
      end() {},
    };
    return api;
  };

  const device = {
    features: new Set(),
    limits: { maxTextureDimension2D: 8192, maxSampledTexturesPerShaderStage: 16, maxStorageBuffersPerShaderStage: 8, maxBindGroups: 4 },
    lost,
    queue: {
      writeBuffer(buf, off, data, dataOff = 0, size = undefined) {
        let bytes;
        if (data instanceof ArrayBuffer) bytes = new Uint8Array(data, dataOff, size ?? (data.byteLength - dataOff));
        else if (ArrayBuffer.isView(data)) {
          const bpe = data.BYTES_PER_ELEMENT || 1;
          bytes = new Uint8Array(data.buffer, data.byteOffset + dataOff * bpe, size != null ? size * bpe : (data.byteLength - dataOff * bpe));
        } else return;
        if (buf.data && off + bytes.byteLength <= buf.data.byteLength) buf.data.set(bytes, off);
        log.writes.push({ label: buf.label, off, byteLength: bytes.byteLength });
      },
      writeTexture(dst, data, layout, size) {
        log.texWrites.push({ label: dst.texture?.label ?? '', origin: dst.origin ?? [0, 0, 0], size, byteLength: data.byteLength });
      },
      copyExternalImageToTexture() {},
      submit() {},
      onSubmittedWorkDone() { return Promise.resolve(); },
    },
    createTexture: makeTexture,
    createBuffer: makeBuffer,
    createSampler(desc = {}) { return { __sampler: true, ...desc }; },
    createBindGroupLayout(desc = {}) {
      const bgl = { __bgl: true, entries: desc.entries ?? [] };
      log.bindGroupLayouts.push(bgl);
      return bgl;
    },
    createPipelineLayout(desc = {}) {
      const pl = { __pl: true, bindGroupLayouts: desc.bindGroupLayouts ?? [] };
      log.pipelineLayouts.push(pl);
      return pl;
    },
    createBindGroup(desc = {}) {
      const bg = { __bg: true, label: desc.label ?? '', layout: desc.layout, entries: desc.entries ?? [] };
      log.bindGroups.push(bg);
      return bg;
    },
    createShaderModule(desc = {}) {
      const m = { __mod: true, code: desc.code ?? '', async getCompilationInfo() { return { messages: [] }; } };
      log.shaderModules.push(m);
      return m;
    },
    createRenderPipeline(desc = {}) {
      const p = { __rp: true, desc };
      log.renderPipelines.push(p);
      return p;
    },
    async createRenderPipelineAsync(desc = {}) { return device.createRenderPipeline(desc); },
    createComputePipeline(desc = {}) {
      const p = { __cp: true, desc };
      log.computePipelines.push(p);
      return p;
    },
    async createComputePipelineAsync(desc = {}) { return device.createComputePipeline(desc); },
    createRenderBundleEncoder(desc = {}) {
      const draws = [];
      const bgs = [];
      return {
        setPipeline() {},
        setBindGroup(slot, bg) { bgs.push([slot, bg]); log.boundGroups.push({ label: `bundle(${desc.label ?? ''})`, slot, bg }); },
        setVertexBuffer() {},
        setIndexBuffer() {},
        setStencilReference() {},
        drawIndexed(ic, inst = 1, firstIdx = 0, baseV = 0, firstInst = 0) {
          draws.push({ type: 'drawIndexed', ic, inst, firstIdx, baseV, firstInst, bindGroups: [...bgs] });
        },
        finish() { return { __bundle: true, label: desc.label ?? '', _draws: draws, _bgs: bgs }; },
      };
    },
    createCommandEncoder(desc = {}) {
      return {
        label: desc?.label ?? '',
        beginRenderPass: (d) => makePass('render', d),
        beginComputePass: (d) => makePass('compute', d),
        copyBufferToBuffer() {},
        copyTextureToTexture(src, dst, copySize = [1, 1, 1]) {
          const sz = Array.isArray(copySize) ? copySize : [copySize?.width ?? 1, copySize?.height ?? 1, copySize?.depthOrArrayLayers ?? 1];
          const sZ = (src?.origin?.[2] ?? 0) + (sz[2] ?? 1);
          const dZ = (dst?.origin?.[2] ?? 0) + (sz[2] ?? 1);
          if (src?.texture && sZ > src.texture.depthOrArrayLayers) {
            throw new RangeError(`Dawn copyTextureToTexture src Z OOB: ${sZ} > ${src.texture.depthOrArrayLayers} (${src.texture.label})`);
          }
          if (dst?.texture && dZ > dst.texture.depthOrArrayLayers) {
            throw new RangeError(`Dawn copyTextureToTexture dst Z OOB: ${dZ} > ${dst.texture.depthOrArrayLayers} (${dst.texture.label})`);
          }
          log.texCopies.push({ src, dst, copySize: sz });
        },
        copyTextureToBuffer() {},
        finish() { return { __cmd: true }; },
      };
    },
    importExternalTexture({ source }) {
      const ext = { __isExternalTexture: true, source };
      log.importExternalCalls.push(source);
      return ext;
    },
    pushErrorScope() {},
    async popErrorScope() { return null; },
    addEventListener() {},
    removeEventListener() {},
    destroy() {},
    triggerLost(reason = 'unknown', message = 'simulated TDR') { lostResolve({ reason, message }); },
  };
  return { device, log };
}

function makeFakeCanvas(device, width = 320, height = 180) {
  const swapTex = device.createTexture({ label: 'swapchain', size: [width, height, 1], format: 'bgra8unorm', usage: 16 });
  return {
    width,
    height,
    clientWidth: width,
    clientHeight: height,
    getContext(kind) {
      if (kind !== 'webgpu') return null;
      return {
        configure() {},
        unconfigure() {},
        getCurrentTexture() { return swapTex; },
      };
    },
  };
}

function makeQuadMesh(z = 0) {
  return {
    positions: new Float32Array([-1, -1, z, 1, -1, z, 1, 1, z, -1, 1, z]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]),
    uvs: new Float32Array([0, 1, 1, 1, 1, 0, 0, 0]),
    indices: new Uint16Array([0, 1, 2, 0, 2, 3]),
  };
}

function det3x3(m) {
  return (
    m[0] * (m[5] * m[10] - m[9] * m[6])
    - m[4] * (m[1] * m[10] - m[9] * m[2])
    + m[8] * (m[1] * m[6] - m[5] * m[2])
  );
}

function projectPoint(vp, p) {
  const x = vp[0] * p[0] + vp[4] * p[1] + vp[8] * p[2] + vp[12];
  const y = vp[1] * p[0] + vp[5] * p[1] + vp[9] * p[2] + vp[13];
  const z = vp[2] * p[0] + vp[6] * p[1] + vp[10] * p[2] + vp[14];
  const w = vp[3] * p[0] + vp[7] * p[1] + vp[11] * p[2] + vp[15];
  return [x / w, y / w, z / w, w];
}

// ============================================================================
// TEST 1: IESNA LM-63 Parser (All 4 Horizontal Symmetry Modes + TILT=INCLUDE)
// ============================================================================
test('1. parseIesProfile handles axial, quadrant, bilateral, asymmetric LM-63 files, TILT=INCLUDE, and polar LUTs', () => {
  // 1a. Axial narrow-beam downlight (0..90 deg vertical, 1 horizontal angle)
  const axialIes = `IESNA:LM-63-2002
[TEST] Narrow Downlight
TILT=NONE
1 1200 1.0 5 1 1 2 0.1 0.1 0.05
1.0 1.0 15
0 15 30 45 90
0
1000 800 300 50 0`;
  const pAx = parseIesProfile(axialIes);
  assert.equal(pAx.symmetry, 'axial');
  assert.equal(pAx.peakCandela, 1000);
  assert.ok(Math.abs(pAx.sample(0, 0) - 1000) < 1e-4, 'nadir equals peak candela');
  assert.ok(Math.abs(pAx.sample(0, 137) - 1000) < 1e-4, 'axial symmetry independent of azimuth');
  assert.ok(pAx.sample(0, 0) / Math.max(pAx.sample(45, 0), 1e-3) > 10, 'narrow beam concentrates at nadir');
  assert.equal(pAx.sample(100, 0), 0, 'strict zero uplight above 90 deg for lower-hemisphere luminaire');
  assert.equal(pAx.sample(180, 0), 0);

  const lut = pAx.bakeLut(256, 64, { normalize: true });
  assert.equal(lut.width, 256);
  assert.equal(lut.height, 64);
  assert.ok(lut.data[0] > 0.98, 'normalized LUT nadir pixel near 1.0');
  assert.equal(lut.data[200], 0, 'normalized LUT upper hemisphere strictly 0.0');

  // 1b. Quadrant symmetry (0..90 deg horizontal)
  const quadIes = `IESNA:LM-63-1995
TILT=NONE
1 1000 2.0 3 3 1 2 0 0 0
1.0 1.0 10
0 45 90
0 45 90
100 50 0
100 80 0
100 20 0`;
  const pQuad = parseIesProfile(new TextEncoder().encode(quadIes));
  assert.equal(pQuad.symmetry, 'quadrant');
  assert.equal(pQuad.peakCandela, 200, 'candelaMultiplier 2.0 scales candela values');
  const q20 = pQuad.sample(45, 20);
  assert.ok(Math.abs(q20 - pQuad.sample(45, 160)) < 1e-4, 'quadrant mirror 180-phi');
  assert.ok(Math.abs(q20 - pQuad.sample(45, 200)) < 1e-4, 'quadrant mirror phi-180');
  assert.ok(Math.abs(q20 - pQuad.sample(45, 340)) < 1e-4, 'quadrant mirror 360-phi');

  // 1c. Bilateral symmetry (0..180 deg horizontal)
  const bilatIes = `IESNA:LM-63-2002
TILT=NONE
1 1000 1.0 2 3 1 2 0 0 0
1.0 1.0 10
0 45
0 90 180
100 100
100 60
100 10`;
  const pBi = parseIesProfile(bilatIes);
  assert.equal(pBi.symmetry, 'bilateral');
  assert.ok(Math.abs(pBi.sample(45, 45) - pBi.sample(45, 315)) < 1e-4, 'bilateral mirror across 0-180 plane');
  assert.ok(Math.abs(pBi.sample(45, 0) - pBi.sample(45, 180)) > 80, 'front vs back distinct');

  // 1d. Full asymmetric (0..270 with wraparound 270..360->0) + TILT=INCLUDE skip!
  const asymIes = `IESNA:LM-63-2019
TILT=INCLUDE
1
2
0 90
1.0 0.8
1 1000 1.0 2 4 1 2 0 0 0
1.0 1.0 10
0 45
0 90 180 270
100 200
100 40
100 80
100 120`;
  const pAs = parseIesProfile(asymIes);
  assert.equal(pAs.symmetry, 'full');
  assert.ok(Math.abs(pAs.sample(45, 0) - 200) < 1e-4);
  assert.ok(Math.abs(pAs.sample(45, 90) - 40) < 1e-4);
  assert.ok(Math.abs(pAs.sample(45, 180) - 80) < 1e-4);
  assert.ok(Math.abs(pAs.sample(45, 270) - 120) < 1e-4);
  assert.ok(Math.abs(pAs.sample(45, 315) - 160) < 1e-3, 'smooth 270->360 wraparound averages 120 and 200');

  // 1e. IEEE-754 float16 encoding sanity
  assert.equal(float32ToFloat16(0), 0);
  assert.equal(float32ToFloat16(1), 0x3c00);
  assert.equal(float32ToFloat16(0.5), 0x3800);
  assert.equal(float32ToFloat16(NaN), 0);
  assert.equal(float32ToFloat16(Infinity), 0x7bff);
});

// ============================================================================
// TEST 2: LightCookieSystem Unified 1-Texture Atlas, @group(3) Limits & TDR
// ============================================================================
test('2. LightCookieSystem packs spot 2D, point 6-face cube, dir 2D & IES into 1 rgba16float 2d-array with legal @group(3) limits', () => {
  const { device, log } = makeFakeDevice();
  const pipes = new Pipelines(device, { msaa: 1, swapFormat: 'bgra8unorm' });

  // Verify WebGPU 1.0 stage limits across Group 0 + Group 3!
  const g0Tex = pipes.layouts.mainScene.entries.filter((e) => e.texture).length;
  const g0Buf = pipes.layouts.mainScene.entries.filter((e) => e.buffer?.type === 'read-only-storage').length;
  const g3Tex = pipes.layouts.lightExt.entries.filter((e) => e.texture).length;
  const g3Buf = pipes.layouts.lightExt.entries.filter((e) => e.buffer?.type === 'read-only-storage').length;
  const g3Smp = pipes.layouts.lightExt.entries.filter((e) => e.sampler).length;
  assert.equal(g0Tex, 12, 'Group 0 mainScene stays strictly at 12 sampled textures');
  assert.equal(g0Buf, 5, 'Group 0 mainScene stays strictly at 5 read-only storage buffers');
  assert.equal(g3Tex, 1, 'Group 3 lightExt uses strictly 1 unified 2d-array sampled texture');
  assert.equal(g3Buf, 2, 'Group 3 lightExt uses strictly 2 read-only storage buffers');
  assert.equal(g3Smp, 1, 'Group 3 lightExt uses strictly 1 filtering sampler');
  assert.ok(g0Tex + g3Tex <= 16, 'Total FS sampled textures <= 16');
  assert.ok(g0Buf + g3Buf <= 8, 'Total FS storage buffers <= 8');

  // Create checkerboard 2D cookie + 6-face point cube cookie + narrow IES
  const checker = { width: 2, height: 2, rgba: new Uint8Array([255, 255, 255, 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255, 255]) };
  const mkSolid = (r, g, b) => ({ width: 1, height: 1, rgba: new Uint8Array([r, g, b, 255]) });
  const cubeFaces = [mkSolid(255, 0, 0), mkSolid(0, 0, 255), mkSolid(0, 255, 0), mkSolid(255, 255, 0), mkSolid(255, 0, 255), mkSolid(0, 255, 255)];
  const narrowIes = `IESNA:LM-63-2002\nTILT=NONE\n1 1000 1 3 1 1 2 0 0 0\n1 1 10\n0 20 90\n0\n500 200 0`;

  const sys = new LightCookieSystem(device, pipes.layouts.lightExt, { atlasSize: 64 });
  const lights = [
    { type: 'spot', pos: [0, 4, 0], dir: [0, -1, 0], outerCone: Math.PI / 4, intensity: 10, cookie: checker, cookieIntensity: 0.9, layerMask: 0b0010 },
    { type: 'point', pos: [2, 3, 0], intensity: 15, cookie: cubeFaces, ies: narrowIes, layerMask: 0b0001 },
    { type: 'directional', pos: [0, 10, 0], dir: [0, -1, 0], intensity: 2, cookie: checker, cookieSize: [20, 10], cookieRepeat: true, layerMask: 0b0100 },
  ];
  const env = { sunDir: [0, 1, 0], sunLayerMask: 0b0011, sunCookie: checker };
  const fakeWorld = { getPickLayerMasks: () => ({ data: new Uint32Array([1, 2, 4, 3]), version: 7 }) };

  assert.equal(hasLightExt(lights, env), true);
  assert.equal(hasLightExt([{ type: 'point', pos: [0, 2, 0] }], {}), false);

  const bg = sys.sync(lights, env, null, fakeWorld);
  assert.ok(bg && bg.entries.length === 4, 'group(3) bind group created with 4 entries');
  // Slices: checker (1, cached & reused across spot/dir/sun!) + cubeFaces (6) + narrowIes (1) = 8 slices!
  assert.equal(sys.sliceCount, 8, 'reuses cached cookie slices and allocates 6 consecutive slices for cube cookie + 1 for IES');

  // Inspect packed LightExtGpu storage buffer (96 B/light, 4 entries = 3 lights + 1 trailing sun)
  const f32 = new Float32Array(sys._lightExtBuf.data.buffer);
  const u32 = new Uint32Array(sys._lightExtBuf.data.buffer);
  const i32 = new Int32Array(sys._lightExtBuf.data.buffer);

  // Spot light (index 0): projMatrix maps [0, 0, 0] (directly on spot axis) to NDC (0, 0)
  const spotMat = f32.subarray(0, 16);
  const centerNdc = projectPoint(spotMat, [0, 0, 0]);
  assert.ok(Math.abs(centerNdc[0]) < 1e-5 && Math.abs(centerNdc[1]) < 1e-5 && centerNdc[3] > 0, 'spot cookie matrix centers on light axis');
  const edgeNdc = projectPoint(spotMat, [4, 0, 0]); // 45 deg off axis = outerCone
  assert.ok(Math.abs(Math.abs(edgeNdc[0]) - 1) < 1e-4, 'spot outerCone maps to NDC edge +-1');
  assert.equal(u32[16], 0b0010, 'spot layerMask stored');
  assert.equal(i32[17], 0, 'spot cookieLayer = 0');
  assert.equal(u32[19], LIGHT_EXT_FLAGS.SPOT_2D);

  // Point light (index 1): 6-face cube cookie + IES simultaneously
  const o1 = LIGHT_EXT_STRIDE_FLOATS;
  assert.equal(i32[o1 + 17], 1, 'point cube cookieLayer starts at 1');
  assert.equal(i32[o1 + 18], 7, 'point IES slice at 7');
  assert.equal(u32[o1 + 19], LIGHT_EXT_FLAGS.POINT_CUBE6 | LIGHT_EXT_FLAGS.IES);

  // Directional light (index 2): repeat flag + layerMask
  const o2 = 2 * LIGHT_EXT_STRIDE_FLOATS;
  assert.equal(u32[o2 + 16], 0b0100);
  assert.equal(u32[o2 + 19], LIGHT_EXT_FLAGS.DIR_2D | LIGHT_EXT_FLAGS.REPEAT);

  // Sun trailing entry (index 3 === lights.length)
  const o3 = 3 * LIGHT_EXT_STRIDE_FLOATS;
  assert.equal(u32[o3 + 16], 0b0011, 'sun layerMask stored at index lights.length');
  assert.equal(u32[o3 + 19], LIGHT_EXT_FLAGS.DIR_2D);

  // pickLayerMasks uploaded accurately
  const pmUploaded = new Uint32Array(sys._pickMaskBuf.data.buffer);
  assert.deepEqual([...pmUploaded.subarray(0, 4)], [1, 2, 4, 3]);
  assert.equal(pmUploaded[4], 1, 'slack slots in pickLayerMasks default to 1');

  // TDR rebuild on fresh GPUDevice re-uploads cached slices cleanly
  const { device: dev2 } = makeFakeDevice();
  const pipes2 = new Pipelines(dev2, { msaa: 1, swapFormat: 'bgra8unorm' });
  sys.rebuild(dev2, pipes2.layouts.lightExt);
  const bg2 = sys.sync(lights, env, null, fakeWorld);
  assert.ok(bg2 && bg2 !== bg, 'TDR rebuild produces fresh @group(3) bind group');
  assert.equal(sys.sliceCount, 8, 'all 8 slices restored after TDR');
  sys.destroy();

  // Check normalizeLight preserves all Wave 6 fields cleanly without stripping
  const nl = normalizeLight(lights[0], 0);
  assert.equal(nl.layerMask, 2);
  assert.equal(nl.cookie, checker);
  assert.equal(nl.cookieIntensity, 0.9);
  const nlDefault = normalizeLight({ type: 'point', pos: [0, 2, 0] }, 1);
  assert.equal(nlDefault.layerMask, 1);
});

// ============================================================================
// TEST 3: Planar Mirror Gimbal-Lock-Free Math (det=+1, Straight-Down, 45° Wall, Grazing Guard)
// ============================================================================
test('3. computeReflectedCamera is gimbal-lock-free (straight-down floor, 45° wall), preserves det=+1, projective consistency & grazing clipPlanes fallback', () => {
  // 3a. Straight-down camera looking directly at horizontal floor [0,1,0] with colinear up=[0,1,0]
  const downCam = { pos: [0, 5, 0], target: [0, 0, 0], up: [0, 1, 0], fovY: 50, near: 0.1, far: 100 };
  const rDown = computeReflectedCamera(downCam, [0, 0, 0], [0, 1, 0], { aspect: 16 / 9 });
  assert.ok(rDown, 'straight-down floor camera must not return null');
  assert.ok(rDown.reflViewProj.every(Number.isFinite), 'zero NaNs in reflViewProj looking straight down');
  assert.ok(Math.abs(det3x3(rDown.view) - 1) < 1e-5, `reflected view det must be +1 (got ${det3x3(rDown.view)})`);
  const dotFU = rDown.fwdReflected[0] * rDown.upReflected[0] + rDown.fwdReflected[1] * rDown.upReflected[1] + rDown.fwdReflected[2] * rDown.upReflected[2];
  assert.ok(Math.abs(dotFU) < 1e-6, `reflected F and up must stay strictly orthogonal (dot=${dotFU})`);
  assert.deepEqual(rDown.eyeReflected.map((v) => Math.round(v * 1e4) / 1e4), [0, -5, 0]);
  assert.equal(rDown.useOblique, true);

  // 3b. Projective consistency proof: ray from eye_r through mirror intersection P_floor hits 3D point A at IDENTICAL NDC/UV!
  const cam = { pos: [1, 3, 6], target: [0, 0.5, 0], up: [0, 1, 0], fovY: 48, near: 0.1, far: 200 };
  const rFloor = computeReflectedCamera(cam, [0, 0, 0], [0, 1, 0], { aspect: 1.5 });
  assert.ok(Math.abs(det3x3(rFloor.view) - 1) < 1e-5);
  const A = [1.5, 2.0, -1.0];
  const er = rFloor.eyeReflected;
  const tHit = (0 - er[1]) / (A[1] - er[1]); // intersection of segment (eye_r, A) with floor y = 0
  const pFloor = [er[0] + tHit * (A[0] - er[0]), 0, er[2] + tHit * (A[2] - er[2])];
  const ndcA = projectPoint(rFloor.reflViewProj, A);
  const ndcP = projectPoint(rFloor.reflViewProj, pFloor);
  assert.ok(Math.abs(ndcA[0] - ndcP[0]) < 1e-5 && Math.abs(ndcA[1] - ndcP[1]) < 1e-5, 'projective floor lookup matches reflected 3D point identically');

  // 3c. 45-degree angled wall mirror (n = normalize([1, 0, 1]))
  const n45 = [Math.SQRT1_2, 0, Math.SQRT1_2];
  const wallCam = { pos: [4, 2, 4], target: [0, 1, 0], up: [0, 1, 0], fovY: 50, near: 0.1, far: 100 };
  const rWall = computeReflectedCamera(wallCam, [0, 0, 0], n45, { aspect: 1.0 });
  assert.ok(rWall && Math.abs(det3x3(rWall.view) - 1) < 1e-5, '45° wall keeps det=+1 (unmodified CCW culling)');
  const B = [2.5, 1.5, 1.0];
  const erw = rWall.eyeReflected;
  const num = -(n45[0] * erw[0] + n45[2] * erw[2]);
  const den = n45[0] * (B[0] - erw[0]) + n45[2] * (B[2] - erw[2]);
  const tW = num / den;
  const pWall = [erw[0] + tW * (B[0] - erw[0]), erw[1] + tW * (B[1] - erw[1]), erw[2] + tW * (B[2] - erw[2])];
  const ndcB = projectPoint(rWall.reflViewProj, B);
  const ndcPW = projectPoint(rWall.reflViewProj, pWall);
  assert.ok(Math.abs(ndcB[0] - ndcPW[0]) < 1e-5 && Math.abs(ndcB[1] - ndcPW[1]) < 1e-5, '45° angled mirror projective UV aligns identically');

  // 3d. Grazing-angle precision guard (cosAngle < 0.08 switches from oblique matrix to Wave 5 clipPlanes!)
  const grazingCam = { pos: [0, 0.25, 10], target: [0, 0.1, -10], up: [0, 1, 0], fovY: 45, near: 0.1, far: 200 };
  const rGraze = computeReflectedCamera(grazingCam, [0, 0, 0], [0, 1, 0], { aspect: 16 / 9, clipBias: 0.005 });
  assert.ok(rGraze);
  assert.ok(rGraze.cosAngle < 0.08, `expected grazing cosAngle < 0.08 (got ${rGraze.cosAngle})`);
  assert.equal(rGraze.useOblique, false, 'grazing angle disables oblique skew and delegates to Wave 5 clipPlanes');
  assert.deepEqual(rGraze.clipPlane, [0, 1, 0, -0.005]);

  // 3e. Behind-plane early-out cull
  const behindCam = { pos: [0, -1, 5], target: [0, 0, 0], up: [0, 1, 0] };
  assert.equal(computeReflectedCamera(behindCam, [0, 0, 0], [0, 1, 0]), null, 'camera behind mirror returns null');

  // 3f. Oriented mirror plane mesh CCW winding matches +normal
  const mesh45 = buildMirrorPlaneMesh([1, 2, 3], n45, [4, 4]);
  const p0 = mesh45.positions.subarray(0, 3), p1 = mesh45.positions.subarray(3, 6), p2 = mesh45.positions.subarray(6, 9);
  const e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
  const e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
  const cr = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
  const crLen = Math.hypot(...cr);
  assert.ok((cr[0] / crLen) * n45[0] + (cr[1] / crLen) * n45[1] + (cr[2] / crLen) * n45[2] > 0.9999, 'mirror plane CCW normal matches +normal');
});

// ============================================================================
// TEST 4: Pipelines 21-Bit Keys, Dynamic @group(3) Layout & External Textures
// ============================================================================
test('4. Pipelines 21-bit keys are collision-free, @group(3) attaches only on G4_LIGHT_EXT, and extra-shaders supports texture_external + dynamic maxExt', () => {
  const { device, log } = makeFakeDevice();
  const pipes = new Pipelines(device, { msaa: 1, swapFormat: 'bgra8unorm' });
  pipes.setLightmapInjector(injectLightmapWgsl);
  pipes.setLightExtInjector(injectLightExtWgsl);

  // 4a. 21-bit _key collision-free check across bits 18..20, simpleFlags 0..7, lean vs non-lean
  const seen = new Set();
  const baseTraits = [0, traitBits({ CLIP: 1 }), traitBits({ LIGHTMAP: 1 }), traitBits({ LIGHT_EXT: 1 }), traitBits({ CLIP: 1, LIGHTMAP: 1, LIGHT_EXT: 1 }), 0x1fffff];
  for (const name of ['pO', 'pODirect', 'skyDirect']) {
    for (let sf = 0; sf < 8; sf++) {
      pipes.simpleFlags = sf;
      for (const t of baseTraits) {
        const k = pipes._key(name, t);
        assert.ok(Number.isSafeInteger(k), 'integer key stays exact IEEE-754 integer');
        assert.ok(!seen.has(k), `key collision for ${name} sf=${sf} t=${t}`);
        seen.add(k);
      }
    }
  }

  // 4b. Zero-cost-when-off layout vs 4-group layout when LIGHT_EXT is ON
  const offDesc = pipes._desc(pipes.described.pO, traitBits({ SKY: 1 }));
  assert.equal(offDesc.layout.bindGroupLayouts.length, 2, 'standard PBR stays 2 bind groups when G4_LIGHT_EXT is off');
  assert.ok(!offDesc.fragment.module.code.includes('@group(3)'), 'zero @group(3) bindings in shader when G4_LIGHT_EXT is off');

  const onDesc = pipes._desc(pipes.described.pO, traitBits({ SKY: 1, LIGHTMAP: 1, LIGHT_EXT: 1 }));
  assert.equal(onDesc.layout.bindGroupLayouts.length, 4, 'PBR upgrades to 4 bind groups [mainScene, mi, empty, lightExt] when G4_LIGHT_EXT is on');
  assert.equal(onDesc.layout.bindGroupLayouts[2], pipes.layouts.empty);
  assert.equal(onDesc.layout.bindGroupLayouts[3], pipes.layouts.lightExt);
  assert.ok(onDesc.fragment.module.code.includes('@group(3)@binding(0)var<storage,read>lightExt:array<LightExtGpu>;'));
  assert.ok(onDesc.fragment.module.code.includes('textureNumLayers(extAlbedoTex)'));

  // 4c. Dynamic defineMaterial maxExt (4 when G4_LIGHT_EXT off, 3 when G4_LIGHT_EXT on -> FS sampled <= 16!)
  const fourTex = { t0: {}, t1: {}, t2: {}, t3: {} };
  assert.equal(normalizeExtTextureSpecs(fourTex, null, 16, false).length, 4, 'allows 4 external textures when G4_LIGHT_EXT is off');
  assert.equal(normalizeExtTextureSpecs(fourTex, null, 16, true).length, 3, 'clamps to 3 external textures when G4_LIGHT_EXT is on (12+3+1=16)');

  // 4d. dimension: 'external' -> texture_external + importExternalTexture + 2D fallback when paused
  const fakeVideo = { readyState: 4, videoWidth: 640, videoHeight: 360 };
  const extSpecs = normalizeExtTextureSpecs({ vid: { dimension: 'external', source: fakeVideo } });
  assert.equal(extSpecs[0].dimension, 'external');
  const wgslBind = buildExternalTextureBindingsWgsl(extSpecs, false);
  assert.ok(wgslBind.includes('var vid:texture_external;'));

  const fakeScene = { device, layouts: pipes.layouts, makeBuffer: (sz, u) => device.createBuffer({ size: sz, usage: u }) };
  const mat = { extTexSpecs: extSpecs, uniforms: null, extTexViews: {} };
  const bgLive = buildFieldGroup2(fakeScene, mat);
  assert.equal(log.importExternalCalls.length, 1, 'ready video invokes device.importExternalTexture');
  assert.equal(bgLive.entries[1].resource.__isExternalTexture, true);

  // Paused video (readyState < 2) falls back safely to 1x1 2D GPUTextureView (WebGPU 1.0 legal!)
  const pausedVideo = { readyState: 0, videoWidth: 0, videoHeight: 0 };
  const matPaused = { extTexSpecs: normalizeExtTextureSpecs({ vid: { dimension: 'external', source: pausedVideo } }), uniforms: null, extTexViews: {} };
  const bgPaused = buildFieldGroup2(fakeScene, matPaused);
  assert.equal(log.importExternalCalls.length, 1, 'paused video does not call importExternalTexture');
  assert.ok(bgPaused.entries[1].resource.__viewOf, 'paused video falls back to 1x1 2D GPUTextureView');
});

// ============================================================================
// TEST 5: End-to-End WebGpuCinemaRenderer (Zero-Cost-Off, Layers, Cookies, Mirrors, Selection, TDR)
// ============================================================================
test('5. WebGpuCinemaRenderer wires externalTextures=true, layerMask across draw/shadow/pick/bundles, cookies, planar mirrors, selection & TDR recovery', async () => {
  const { device, log } = makeFakeDevice();
  const canvas = makeFakeCanvas(device);
  const origNav = globalThis.navigator;
  Object.defineProperty(globalThis, 'navigator', {
    configurable: true,
    value: {
      userAgent: 'NodeTest',
      gpu: {
        getPreferredCanvasFormat: () => 'bgra8unorm',
        requestAdapter: async () => ({ info: { vendor: 'test' }, features: new Set(), limits: device.limits, requestDevice: async () => device }),
      },
    },
  });

  try {
    const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: true, recoveryBackoffMs: [5] });
    await r.init(canvas, { gpu: { adapter: { info: { vendor: 'test' }, features: new Set(), limits: device.limits }, device, ownsDevice: false } });
    assert.equal(r.capabilities().externalTextures, true, 'capabilities().externalTextures must honestly report true');

    // 5a. Default scene: zero Wave 6B overhead when features are off
    await r.setScene({
      objects: [
        { id: 'boxA', mesh: makeQuadMesh(0), material: { color: [1, 0, 0] }, layerMask: 1 },
        { id: 'boxB', mesh: makeQuadMesh(-1), material: { color: [0, 1, 0] }, layerMask: 2 },
      ],
    });
    assert.equal(r._lightCookies, null, 'no LightCookieSystem allocated when lights lack cookies/IES/custom layers');
    assert.equal(r._planarMirrors, null, 'no PlanarMirrorManager allocated when no mirrors added');
    assert.equal(r._liveTex, null, 'no LiveTextureManager allocated when no external textures created');
    assert.equal(r._selectionPass, null, 'no SelectionOutlinePass allocated when selection empty');

    const cam = { pos: [0, 2, 5], target: [0, 0, 0], up: [0, 1, 0], fovY: 48 };
    // 5b. Camera layerMask filtering + separate per-layer GPURenderBundle caching
    log.draws.length = 0;
    r.render({ ...cam, layerMask: 1 }, 0.016, { force: true });
    const drawsL1 = log.draws.filter((d) => d.type === 'drawIndexed' && d.label.includes('opaque'));
    assert.equal(drawsL1.length, 1, 'layerMask=1 renders only boxA (1 indexed draw)');

    log.draws.length = 0;
    r.render({ ...cam, layerMask: 2 }, 0.032, { force: true });
    const drawsL2 = log.draws.filter((d) => d.type === 'drawIndexed' && d.label.includes('opaque'));
    assert.equal(drawsL2.length, 1, 'layerMask=2 renders only boxB (1 indexed draw)');
    assert.notEqual(drawsL1[0].firstInst, drawsL2[0].firstInst, 'layerMask=1 and layerMask=2 draw distinct instances');

    log.draws.length = 0;
    r.setCameraLayerMask(3);
    assert.equal(r.getCameraLayerMask(), 3);
    r.render(cam, 0.048, { force: true });
    const drawsL3 = log.draws.filter((d) => d.type === 'drawIndexed' && d.label.includes('opaque'));
    assert.equal(drawsL3.length, 2, 'layerMask=3 renders both boxA and boxB');
    assert.ok((r._bundles.byLayer?.size ?? 0) >= 2, 'GPURenderBundle caches isolated per layerMask');

    // 5c. pickAt respects opts.layerMask!
    log.draws.length = 0;
    await r.pickAt(160, 90, { layerMask: 2 });
    const pickDraws = log.draws.filter((d) => d.type === 'drawIndexed');
    assert.equal(pickDraws.length, 1, 'pickAt({ layerMask: 2 }) renders only layer-2 object into pick buffer');
    assert.equal(pickDraws[0].firstInst, drawsL2[0].firstInst);

    // 5d. Light cookies + per-light layerMask + shadow slice layerMask
    const checker = { width: 2, height: 2, rgba: new Uint8Array([255, 255, 255, 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255, 255]) };
    r.setLights([{ type: 'spot', pos: [0, 4, 2], dir: [0, -1, -0.5], intensity: 20, castShadow: true, cookie: checker, layerMask: 2 }]);
    r.render(cam, 0.064, { force: true });
    await r._lightCookiesLoading;
    assert.ok(r._lightCookies && r._lightCookies.hasActive, 'LightCookieSystem lazily loaded and activated');
    assert.equal(r._localShadowMasks[0], 2, 'packLights records light layerMask for local shadow slice 0');
    log.boundGroups.length = 0;
    r.render(cam, 0.080, { force: true });
    assert.ok((r._pipes.traits & traitBits({ LIGHT_EXT: 1 })) !== 0, 'G4_LIGHT_EXT trait bit enabled');
    assert.ok(log.boundGroups.some((b) => b.slot === 3 && b.bg === r._bg.lightExt), '@group(3) lightExt bound on draw pass');

    // 5e. Planar reflection mirror: pre-frame capture, self-exclusion, non-recursive _aside guard, dispose
    const mirror = await r.addPlanarMirror('floorMirror', { pos: [0, -1, 0], normal: [0, 1, 0], size: [8, 8], resolutionScale: 0.5 });
    assert.ok(mirror && mirror.id === 'floorMirror');
    r.render(cam, 0.096, { force: true });
    assert.ok(mirror.texture && mirror.view, 'planar mirror allocated reflection texture and view');
    assert.equal(mirror.texture.width, 160, 'resolutionScale 0.5 of 320 -> 160');
    assert.equal(mirror.texture.height, 90, 'resolutionScale 0.5 of 180 -> 90');
    assert.equal(mirror.culled, false);
    // Verify recursive _aside guard skips mirror updates!
    r._aside = true;
    assert.equal(mirror.update(cam, 0.112), false, 'mirror update skipped while renderer._aside === true');
    r._aside = false;

    // 5f. Selection outline: activates lazily & cleans up cleanly when cleared
    await r.setSelection(['boxA'], { color: '#00ff00', width: 4 });
    assert.ok(r._selectionIds?.has('boxA'));
    assert.ok(r._selectionPass, 'SelectionOutlinePass loaded from style-toon.mjs');
    r.render(cam, 0.112, { force: true });
    await r.setSelection([]);
    assert.equal(r._selectionIds, null);
    assert.equal(r._selectionPass, null, 'clearing selection frees SelectionOutlinePass (0 cost when off)');

    // 5f2. Live external texture seam with Lane 6A video-textures.mjs + HDR transparent renderOrder sort
    const fakeCanvasSrc = { width: 16, height: 16, getContext: () => null };
    const extTex = await r.createExternalTexture(fakeCanvasSrc, { autoUpdate: false });
    assert.ok(extTex && r._liveTex && r._liveTex.count >= 1, 'createExternalTexture initializes LiveTextureManager');
    r.render(cam, 0.120, { force: true });
    extTex.dispose();

    // Add two blended transparent quads at different Z with inverted renderOrder -> renderOrder MUST take precedence!
    r.addObject({ id: 'trNear', mesh: makeQuadMesh(1.0), material: { color: [1, 0, 0], opacity: 0.5 }, renderOrder: 1 });
    r.addObject({ id: 'trFar', mesh: makeQuadMesh(-2.0), material: { color: [0, 0, 1], opacity: 0.5 }, renderOrder: 2 });
    await r.whenReady();
    log.draws.length = 0;
    r.render(cam, 0.128, { force: true });
    const trDraws = log.draws.filter((d) => d.type === 'drawIndexed' && d.label === 'hdr-transparent');
    assert.equal(trDraws.length, 4, 'both transparent quads rendered in mirror reflection pass (2) and main pass (2)');
    const nearSlot = r._world.records.find('trNear').slot;
    const farSlot = r._world.records.find('trFar').slot;
    assert.equal(trDraws[2].firstInst, nearSlot, 'renderOrder=1 quad draws first in main pass despite being closer');
    assert.equal(trDraws[3].firstInst, farSlot, 'renderOrder=2 quad draws second in main pass despite being farther');

    // 5g. TDR device-loss recovery replays lightCookies, planarMirrors, and selection!
    await r.setSelection(['boxB'], { color: '#ffaa22', width: 3 });
    let restoredInfo = null;
    r.opts.onDeviceRestored = (info) => { restoredInfo = info; };
    const { device: dev2 } = makeFakeDevice();
    Object.defineProperty(globalThis, 'navigator', {
      configurable: true,
      value: {
        userAgent: 'NodeTest',
        gpu: {
          getPreferredCanvasFormat: () => 'bgra8unorm',
          requestAdapter: async () => ({ info: { vendor: 'test2' }, features: new Set(), limits: dev2.limits, requestDevice: async () => dev2 }),
        },
      },
    });
    device.triggerLost('unknown', 'test TDR');
    await new Promise((res) => setTimeout(res, 60));
    await r._recovery;
    assert.ok(restoredInfo && restoredInfo.device === dev2, 'TDR runRecover restored renderer on fresh GPUDevice');
    assert.ok(r._lightCookies && r._lightCookies.device === dev2, 'LightCookieSystem rebuilt on recovered device');
    assert.ok(r._planarMirrors && r._planarMirrors.count === 1, 'PlanarMirrorManager preserved across TDR');
    assert.ok(r._selectionPass && r._selectionPass.device === dev2, 'SelectionOutlinePass replayed on recovered device');

    mirror.dispose();
    assert.equal(r._planarMirrors.count, 0);
    r.dispose();
  } finally {
    Object.defineProperty(globalThis, 'navigator', { configurable: true, value: origNav });
  }
});

// ============================================================================
// TEST 6: Live Rust Naga 31.0.1 WGSL Validation of ALL Wave 6B Shaders
// ============================================================================
test('6. Live Rust Naga 31.0.1 validates ALL Wave 6B WGSL shaders (LIGHTMAP, LIGHT_EXT @group(3), CLIP+LM+LEXT, Mirror, texture_external)', async (t) => {
  const here = dirname(fileURLToPath(import.meta.url));
  const loaderPath = resolve(here, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs');
  if (!existsSync(loaderPath)) {
    t.skip('Sibling gelatin-three-bridge Naga WASM validator not present');
    return;
  }
  const { validateWgsl } = await import(`file://${loaderPath.replace(/\\/g, '/')}`);

  const mirrorGraph = createPlanarMirrorFieldGraph();
  const mirrorWgsl = buildCustomFieldPbrWgsl(withLiveUniforms(mirrorGraph.wgsl, mirrorGraph.uniforms), 'mesh', {
    textures: mirrorGraph.textures,
    lightExtActive: true,
  });

  const extVideoWgsl = buildCustomFieldPbrWgsl(`
fn g4_eval_material(fi: G4FieldInput) -> G4MaterialOut {
  let c = textureSampleBaseClampToEdge(vidTex, vidSmp, fi.uv).rgb;
  return G4MaterialOut(c, 0.5, 0.0, 0.0, vec3f(0.0), 0.0);
}`, 'mesh', {
    textures: { vidTex: { dimension: 'external', samplerName: 'vidSmp' } },
    lightExtActive: true,
  });

  const cases = [
    ['PBR_MESH + LIGHTMAP', injectLightmapWgsl(PBR_MESH_WGSL)],
    ['PBR_MESH + LIGHT_EXT (@group(3))', injectLightExtWgsl(PBR_MESH_WGSL)],
    ['PBR_MESH + CLIP + LIGHTMAP + LIGHT_EXT', injectLightExtWgsl(injectLightmapWgsl(injectClipWgsl(PBR_MESH_WGSL)))],
    ['PBR_DIRECT_MESH + LIGHTMAP + LIGHT_EXT', injectLightExtWgsl(injectLightmapWgsl(PBR_DIRECT_MESH_WGSL))],
    ['PBR_MESH_SKINNED (crowd) + LIGHTMAP + LIGHT_EXT', injectLightExtWgsl(injectLightmapWgsl(patchCrowdSkinWgsl(PBR_MESH_SKINNED_WGSL)))],
    ['PBR_SCATTER + LIGHTMAP + LIGHT_EXT', injectLightExtWgsl(injectLightmapWgsl(PBR_SCATTER_WGSL))],
    ['PBR_MRT + LIGHTMAP + LIGHT_EXT', injectLightExtWgsl(injectLightmapWgsl(PBR_MRT_WGSL))],
    ['PLANAR_MIRROR_FIELD_WGSL + LIGHT_EXT', injectLightExtWgsl(mirrorWgsl), false],
    ['defineMaterial(dimension: external) + LIGHT_EXT', injectLightExtWgsl(extVideoWgsl), true],
    ['MRT Impostor AOVs (albedo/normal/depth coverage alpha)', buildMrtAovWgsl([
      { index: 0, aov: 'albedo', format: 'rgba8unorm' },
      { index: 1, aov: 'normal', format: 'rgba8unorm' },
      { index: 2, aov: 'depth', format: 'r32float' },
    ]), false],
  ];

  for (const [label, wgsl, allowExtCap] of cases) {
    const res = await validateWgsl(wgsl);
    if (allowExtCap && !res.ok && /TEXTURE_EXTERNAL/.test(String(res.error))) continue;
    assert.equal(res.ok, true, `Naga 31.0.1 failed on ${label}: ${res.error ?? JSON.stringify(res)}`);
  }
});

// ============================================================================
// TEST 7: Permanent RTX 3060 Hardware Regression Suite (Bugs #1, #2, #3, #4, #5, #7)
// ============================================================================
test('7. RTX 3060 hardware regressions (#1 updateTexture args, #2 cold-start setScene cookies, #3 lightmap albedoTex branch, #4 cookie atlas copy OOB, #5 planar mirror RTT hazard, #7 MRT impostor alpha)', async () => {
  // --- Regression #3: injectLightmapWgsl branches on (mf0 & 16u) != 0u between albedoTex & extAlbedoTex ---
  const lmWgsl = injectLightmapWgsl(PBR_MESH_WGSL);
  assert.ok(lmWgsl.includes('let lEx=(mf0&16u)!=0u;'), '#3: lightmap WGSL checks material ext-atlas flag (mf0 & 16u)');
  assert.ok(lmWgsl.includes('select(textureNumLayers(albedoTex),textureNumLayers(extAlbedoTex),lEx)'), '#3: bounds check selects active array layer count');
  assert.ok(lmWgsl.includes('textureSampleLevel(albedoTex,texSampler,lU,u32(lL)+lO,0.0)'), '#3: samples main albedoTex when (mf0 & 16u) == 0u');
  assert.ok(lmWgsl.includes('textureSampleLevel(extAlbedoTex,texSampler,lU,u32(lL)+lO,0.0)'), '#3: samples extAlbedoTex when (mf0 & 16u) != 0u');

  // --- Regression #7: MRT AOV fs_mrt uses evalPbrCore(i, ff, true, true) for coverage alpha (not indShare) ---
  const mrtImp = buildMrtAovWgsl([
    { index: 0, aov: 'albedo', format: 'rgba8unorm' },
    { index: 1, aov: 'normal', format: 'rgba8unorm' },
    { index: 2, aov: 'depth', format: 'r32float' },
  ]);
  assert.ok(mrtImp.includes('evalPbrCore(i, ff, true, true)'), '#7: fs_mrt requests coverage alpha (isBlend=true, holes=true) so opaque impostor alpha is 1.0');
  assert.ok(!mrtImp.includes('evalPbrCore(i, ff, false, false)'), '#7: fs_mrt must never write indShare into albedo.a');

  // --- Regression #4: cookie-ies-atlas growth 1->6 and 1->7 never copies past oldAtlas.depthOrArrayLayers ---
  const mkSolid = (r, g, b) => ({ width: 2, height: 2, rgba: new Uint8Array(16).fill(0).map((_, k) => [r, g, b, 255][k & 3]) });
  const cube6 = [mkSolid(255, 0, 0), mkSolid(0, 255, 0), mkSolid(0, 0, 255), mkSolid(255, 255, 0), mkSolid(255, 0, 255), mkSolid(0, 255, 255)];
  const spot2d = mkSolid(255, 255, 255);
  {
    // 4a: First cookie is 6-face cube (0 -> 6 slices on 1-layer initial atlas -> 0 layers copied!)
    const { device, log } = makeFakeDevice();
    const pipes = new Pipelines(device, { msaa: 1, swapFormat: 'bgra8unorm' });
    const sys = new LightCookieSystem(device, pipes.layouts.lightExt, { atlasSize: 64 });
    sys.sync([{ type: 'point', pos: [0, 2, 0], intensity: 10, cookie: cube6 }], {});
    assert.equal(sys.sliceCount, 6);
    assert.equal(log.texCopies.length, 0, '#4a: 0->6 initial cube growth must NOT copy empty oldAtlas');
    sys.destroy();
  }
  {
    // 4b: First 2D cookie (slice 0), then 6-face cube (1 -> 7 slices on 1-layer atlas -> copy strictly 1 layer!)
    const { device, log } = makeFakeDevice();
    const pipes = new Pipelines(device, { msaa: 1, swapFormat: 'bgra8unorm' });
    const sys = new LightCookieSystem(device, pipes.layouts.lightExt, { atlasSize: 64 });
    sys.sync([{ type: 'spot', pos: [0, 4, 0], dir: [0, -1, 0], intensity: 10, cookie: spot2d }], {});
    sys.sync([
      { type: 'spot', pos: [0, 4, 0], dir: [0, -1, 0], intensity: 10, cookie: spot2d },
      { type: 'point', pos: [1, 2, 0], intensity: 10, cookie: cube6 },
    ], {});
    assert.equal(sys.sliceCount, 7);
    assert.equal(log.texCopies.length, 1, '#4b: 1->7 growth copies exactly 1 existing slice');
    assert.equal(log.texCopies[0].copySize[2], 1, '#4b: copySize[2] equals prevSlices (1 <= oldAtlas.depthOrArrayLayers)');
    sys.destroy();
  }

  // --- Regressions #1, #2, #5 on live WebGpuCinemaRenderer with Dawn hazard-checking fake GPU ---
  const { device, log } = makeFakeDevice();
  const canvas = makeFakeCanvas(device);
  const origNav = globalThis.navigator;
  Object.defineProperty(globalThis, 'navigator', {
    configurable: true,
    value: {
      userAgent: 'NodeTest',
      gpu: {
        getPreferredCanvasFormat: () => 'bgra8unorm',
        requestAdapter: async () => ({ info: { vendor: 'test' }, features: new Set(), limits: device.limits, requestDevice: async () => device }),
      },
    },
  });
  try {
    const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
    await r.init(canvas, { gpu: { adapter: { info: { vendor: 'test' }, features: new Set(), limits: device.limits }, device, ownsDevice: false } });
    const cam = { pos: [0, 2, 6], target: [0, 0, 0], up: [0, 1, 0], fovY: 48 };

    // --- Regression #2: Cold-start setScene() with cookie + layerMask draws immediately on Frame 0 (zero blank frames!) ---
    await r.setScene({
      objects: [
        { id: 'floor', mesh: makeQuadMesh(0), material: { color: [0.8, 0.8, 0.8] }, layerMask: 1 },
        { id: 'hero', mesh: makeQuadMesh(-1), material: { color: [0.9, 0.3, 0.2] }, layerMask: 2 },
      ],
      lights: [
        { type: 'spot', pos: [0, 4, 2], dir: [0, -1, -0.5], intensity: 20, cookie: spot2d, layerMask: 2 },
      ],
    });
    assert.ok(r._lightCookies?.hasActive, '#2: LightCookieSystem loaded & synced BEFORE setScene() resolves');
    assert.ok((r._pipes.traits & traitBits({ LIGHT_EXT: 1 })) !== 0, '#2: LIGHT_EXT trait bit active BEFORE Frame 0');
    assert.ok(r._bg.lightExt, '#2: @group(3) bind group ready BEFORE Frame 0');
    log.draws.length = 0;
    log.boundGroups.length = 0;
    r.render({ ...cam, layerMask: 3 }, 0.016, { force: true });
    const f0Draws = log.draws.filter((d) => d.type === 'drawIndexed' && d.label.includes('opaque'));
    assert.equal(f0Draws.length, 2, '#2: Frame 0 synchronous render draws all 2 objects immediately (zero blank frames)');
    assert.ok(log.boundGroups.some((b) => b.slot === 3 && b.bg === r._bg.lightExt), '#2: Frame 0 binds @group(3) immediately');

    // --- Regression #1: updateTexture forwards (targetOrSource, slot, r._world) in exact order ---
    const canvas2d = { width: 8, height: 8, getContext: () => null };
    const extHandle = await r.createExternalTexture(canvas2d, { autoUpdate: false });
    assert.ok(extHandle && r._liveTex);
    const seenArgs = [];
    const origUpd = r._liveTex.updateTexture.bind(r._liveTex);
    r._liveTex.updateTexture = (targetOrSource, slot, world) => {
      seenArgs.push([targetOrSource, slot, world]);
      return origUpd(targetOrSource, slot, world);
    };
    const updOk = await r.updateTexture(canvas2d, 'baseColor');
    assert.equal(seenArgs.length, 1, '#1: LiveTextureManager.updateTexture called once');
    assert.equal(seenArgs[0][0], canvas2d, '#1: arg0 is targetOrSource (not r._world)');
    assert.equal(seenArgs[0][1], 'baseColor', '#1: arg1 is slot');
    assert.equal(seenArgs[0][2], r._world, '#1: arg2 is r._world');
    assert.equal(updOk, true, '#1: updateTexture succeeds and returns true');
    extHandle.dispose();

    // --- Regression #5: addPlanarMirror multi-frame RTT never binds mirror @group(2) while targetTexture is RenderAttachment ---
    const mirror = await r.addPlanarMirror('floor_mirror', { pos: [0, -1, 0], normal: [0, 1, 0], size: [8, 8], resolutionScale: 0.5 });
    await r.whenReady();
    // Frame 0 creates & attaches mirror.texture -> Frame 1 & Frame 2 reuse mirror.texture as RenderAttachment!
    // Dawn hazard checker in makeFakeDevice() throws immediately if mirror's @group(2) is ever bound during RTT!
    r.render({ ...cam, layerMask: 3 }, 0.032, { force: true });
    r.render({ ...cam, layerMask: 3 }, 0.048, { force: true });
    r.render({ ...cam, layerMask: 3 }, 0.064, { force: true });
    assert.equal(log.usageHazards.length, 0, '#5: zero TextureBinding|RenderAttachment hazards across multi-frame planar mirror renders');
    assert.equal(r._asideExclude, null, '#5: r._asideExclude restored cleanly after RTT');
    mirror.dispose();
    r.dispose();
  } finally {
    Object.defineProperty(globalThis, 'navigator', { configurable: true, value: origNav });
  }
});
