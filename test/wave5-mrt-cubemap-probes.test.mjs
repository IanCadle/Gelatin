// Wave 5 Lane 5C — Behavioral, Analytic, & Live Naga 31.0.1 WGSL Tests for:
//  - Multi-attachment MRT `renderToTexture` (`validateMrtAttachments`, `buildMrtAovWgsl`, `runMrtRtt`)
//  - 6-Face `renderToCubemap` + FIS PMREM + L2 SH (`CUBEMAP_FACES` handedness, Y-flip blit, `prefilterCubemapTexture`)
//  - Live BPCEM `setReflectionProbes` & `bakeReflectionProbes` (`LocalProbePool`, `LocalProbeCompositePass`, `Phase3Extension`, octahedral projection)
//  - Slab streaming `runUpdateMeshVertices`, unique-edge `ensureWireframeIndices`, `runSetClipPlanes`, and `mountViewer` Wave 5 API surface
import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';

import { mat4, vec3, createScene } from '../src/core/index.mjs';
import { bevelBox } from '../src/geom/index.mjs';
import { canvas as makeFakeCanvas, install as installFakeGpu } from './helpers/fake-gpu.mjs';
import {
  CUBEMAP_FACES,
  CUBEMAP_YFLIP_WGSL,
  CUBE_TO_OCT_ARRAY_WGSL,
  MRT_FORMAT_BPP,
  validateMrtAttachments,
  buildMrtAovWgsl,
  runMrtRtt,
  runRenderToCubemapOp,
  packCubemapToOctLayer,
  bakeReflectionProbesOp,
} from '../src/gpu/cubemap-probes.mjs';
import {
  HDRI_CUBE_MIP_WGSL,
  HDRI_CUBE_FIS_PMREM_WGSL,
  HDRI_CUBE_L2_SH_WGSL,
  prefilterCubemapTexture,
} from '../src/gpu/hdri.mjs';
import {
  LOCAL_PROBE_STRIDE_FLOATS,
  LOCAL_PROBE_COMPOSITE_WGSL,
  LocalProbePool,
  LocalProbeCompositePass,
  parallaxCorrectRay,
} from '../src/gpu/ssr-probes.mjs';
import { Phase3Extension } from '../src/gpu/phase3-ext.mjs';
import {
  buildCapabilitiesOp,
  runUpdateMeshVertices,
  ensureWireframeIndices,
  runSetClipPlanes,
  runRtt,
  runPick,
} from '../src/gpu/renderer-ops.mjs';
import { mountViewer } from '../src/viewer/index.mjs';

// ---------------------------------------------------------------------------
// Live Rust Naga 31.0.1 WGSL validator loader (sibling `@gelatin/three-bridge` WASM)
// ---------------------------------------------------------------------------
async function loadLiveNagaValidator() {
  const bridgeUrl = new URL('../../gelatin-three-bridge/src/glsl-bridge-loader.mjs', import.meta.url);
  if (!fs.existsSync(fileURLToPath(bridgeUrl))) return null;
  const mod = await import(bridgeUrl.href);
  return typeof mod.validateWgsl === 'function' ? mod.validateWgsl : null;
}

// ---------------------------------------------------------------------------
// Minimal faithful WebGPU mock device + renderer harness (zero GPU/Chrome required)
// ---------------------------------------------------------------------------
function installWebGpuGlobals() {
  const prev = {
    GPUTextureUsage: globalThis.GPUTextureUsage,
    GPUBufferUsage: globalThis.GPUBufferUsage,
    GPUShaderStage: globalThis.GPUShaderStage,
    GPUMapMode: globalThis.GPUMapMode,
  };
  globalThis.GPUTextureUsage ??= {
    COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16,
  };
  globalThis.GPUBufferUsage ??= {
    MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256,
  };
  globalThis.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
  globalThis.GPUMapMode ??= { READ: 1, WRITE: 2 };
  return () => {
    for (const [k, v] of Object.entries(prev)) {
      if (v === undefined) delete globalThis[k];
      else globalThis[k] = v;
    }
  };
}

function createMockDevice(limitOverrides = {}) {
  const textures = [];
  const buffers = [];
  const writes = [];
  const renderPasses = [];
  const computeDispatches = [];
  let submits = 0;

  const device = {
    limits: {
      maxColorAttachments: 8,
      maxColorAttachmentBytesPerSample: 32,
      maxTextureDimension2D: 8192,
      ...limitOverrides,
    },
    createTexture(desc) {
      const t = {
        label: desc.label ?? '',
        width: desc.size[0],
        height: desc.size[1],
        depthOrArrayLayers: desc.size[2] ?? 1,
        mipLevelCount: desc.mipLevelCount ?? 1,
        format: desc.format,
        usage: desc.usage,
        destroyed: false,
        views: [],
        createView(vDesc = {}) {
          const v = { texture: t, ...vDesc };
          t.views.push(v);
          return v;
        },
        destroy() { t.destroyed = true; },
      };
      textures.push(t);
      return t;
    },
    createBuffer(desc) {
      const data = new ArrayBuffer(desc.size);
      const b = {
        label: desc.label ?? '',
        size: desc.size,
        usage: desc.usage,
        destroyed: false,
        _data: data,
        mapAsync: async () => {},
        getMappedRange: () => data,
        unmap: () => {},
        destroy() { b.destroyed = true; },
      };
      buffers.push(b);
      return b;
    },
    createSampler(desc = {}) { return { kind: 'sampler', ...desc }; },
    createShaderModule(desc) { return { kind: 'shader', code: desc.code, label: desc.label }; },
    createBindGroupLayout(desc) { return { kind: 'bgl', ...desc }; },
    createPipelineLayout(desc) { return { kind: 'pl', ...desc }; },
    createBindGroup(desc) { return { kind: 'bg', ...desc }; },
    createRenderPipeline(desc) { return { kind: 'renderPipe', ...desc, getBindGroupLayout: (i) => ({ kind: 'bgl', index: i }) }; },
    createComputePipeline(desc) { return { kind: 'computePipe', ...desc, getBindGroupLayout: (i) => ({ kind: 'bgl', index: i }) }; },
    createCommandEncoder(desc = {}) {
      const rec = { label: desc.label ?? '', copies: [] };
      return {
        beginRenderPass(pDesc) {
          const rp = { label: pDesc.label ?? '', colorAttachments: pDesc.colorAttachments, depthStencilAttachment: pDesc.depthStencilAttachment, draws: [], ended: false };
          renderPasses.push(rp);
          return {
            setPipeline(p) { rp.pipeline = p; },
            setBindGroup(i, bg) { rp.bindGroups = rp.bindGroups ?? {}; rp.bindGroups[i] = bg; },
            setVertexBuffer(i, b) { rp.vbs = rp.vbs ?? {}; rp.vbs[i] = b; },
            setIndexBuffer(b, fmt) { rp.ib = { b, fmt }; },
            draw(v, inst = 1) { rp.draws.push({ kind: 'draw', v, inst }); },
            drawIndexed(c, inst, first, baseV, firstInst) { rp.draws.push({ kind: 'drawIndexed', c, inst, first, baseV, firstInst }); },
            end() { rp.ended = true; },
          };
        },
        beginComputePass(cDesc = {}) {
          const cp = { label: cDesc.label ?? '', dispatches: [], ended: false };
          return {
            setPipeline(p) { cp.pipeline = p; },
            setBindGroup(i, bg) { cp.bindGroups = cp.bindGroups ?? {}; cp.bindGroups[i] = bg; },
            dispatchWorkgroups(x, y = 1, z = 1) {
              cp.dispatches.push([x, y, z]);
              computeDispatches.push({ label: cp.label, workgroups: [x, y, z] });
            },
            end() { cp.ended = true; },
          };
        },
        copyBufferToBuffer(src, so, dst, doff, sz) {
          rec.copies.push({ src, so, dst, doff, sz });
        },
        finish() { return rec; },
      };
    },
    queue: {
      writeBuffer(buf, byteOffset, data, dataOffset = 0, size = undefined) {
        const bytes = ArrayBuffer.isView(data)
          ? new Uint8Array(data.buffer, data.byteOffset + dataOffset * data.BYTES_PER_ELEMENT, size != null ? size * data.BYTES_PER_ELEMENT : data.byteLength - dataOffset * data.BYTES_PER_ELEMENT)
          : new Uint8Array(data, dataOffset, size);
        writes.push({ buf, byteOffset, byteLength: bytes.byteLength, copy: Uint8Array.from(bytes) });
      },
      submit(cmds) { submits += cmds.length; },
      onSubmittedWorkDone: () => Promise.resolve(),
    },
    _log: { textures, buffers, writes, renderPasses, computeDispatches, get submits() { return submits; } },
  };
  return device;
}

// Reference `faceDirCube` from `src/gpu/hdri.mjs:28-34` (exact WebGPU `texture_cube` specification)
function refFaceDirCube(face, u, v) {
  let x = 0, y = 0, z = 0;
  if (face === 0) { x = 1; y = -v; z = -u; }
  else if (face === 1) { x = -1; y = -v; z = u; }
  else if (face === 2) { x = u; y = 1; z = v; }
  else if (face === 3) { x = u; y = -1; z = -v; }
  else if (face === 4) { x = u; y = -v; z = 1; }
  else { x = -u; y = -v; z = -1; }
  const inv = 1 / Math.hypot(x, y, z);
  return [x * inv, y * inv, z * inv];
}

// Reference JS copies of `probeOctUv` (ssr-probes.mjs) & `octUvToDir` (cubemap-probes.mjs)
function refProbeOctUv(d) {
  const s = Math.abs(d[0]) + Math.abs(d[1]) + Math.abs(d[2]);
  let ox = d[0] / s;
  let oz = d[2] / s;
  if (d[1] < 0) {
    const nx = (1 - Math.abs(oz)) * (ox >= 0 ? 1 : -1);
    const nz = (1 - Math.abs(ox)) * (oz >= 0 ? 1 : -1);
    ox = nx;
    oz = nz;
  }
  return [ox * 0.5 + 0.5, oz * 0.5 + 0.5];
}

function refOctUvToDir(uv) {
  let fx = uv[0] * 2 - 1;
  let fz = uv[1] * 2 - 1;
  let y = 1 - Math.abs(fx) - Math.abs(fz);
  if (y < 0) {
    const ox = fx, oz = fz;
    fx = (1 - Math.abs(oz)) * (ox >= 0 ? 1 : -1);
    fz = (1 - Math.abs(ox)) * (oz >= 0 ? 1 : -1);
  }
  const inv = 1 / Math.hypot(fx, y, fz);
  return [fx * inv, y * inv, fz * inv];
}

describe('Wave 5 Lane 5C — MRT, 6-Face Cubemap PMREM, Live BPCEM Probes, & Slab Streaming', () => {
  it('1. Live Rust Naga 31.0.1 validates ALL Wave 5 Lane 5C WGSL shaders (MRT AOVs, Y-flip, Oct-Array, PMREM, L2 SH, LocalProbeComposite)', async () => {
    const validateWgsl = await loadLiveNagaValidator();
    if (!validateWgsl) {
      // Standalone Gelatin checkout without sibling bridge WASM: still assert non-empty WGSL generation
      assert.ok(CUBEMAP_YFLIP_WGSL.length > 50);
      assert.ok(CUBE_TO_OCT_ARRAY_WGSL.length > 50);
      assert.ok(LOCAL_PROBE_COMPOSITE_WGSL.length > 50);
      return;
    }

    const mrt4 = buildMrtAovWgsl([
      { index: 0, format: 'rgba16float', aov: 'beauty' },
      { index: 1, format: 'rgba16float', aov: 'normal' },
      { index: 2, format: 'rgba8unorm', aov: 'albedo' },
      { index: 3, format: 'r32float', aov: 'depth' },
    ]);
    const mrtPick = buildMrtAovWgsl([
      { index: 0, format: 'rgba16float', aov: 'beauty' },
      { index: 1, format: 'r32uint', aov: 'pickId' },
      { index: 2, format: 'rg16float', aov: 'roughness' },
    ]);

    const shaders = [
      ['CUBEMAP_YFLIP_WGSL', CUBEMAP_YFLIP_WGSL],
      ['CUBE_TO_OCT_ARRAY_WGSL', CUBE_TO_OCT_ARRAY_WGSL],
      ['LOCAL_PROBE_COMPOSITE_WGSL', LOCAL_PROBE_COMPOSITE_WGSL],
      ['buildMrtAovWgsl(4-target beauty/normal/albedo/depth)', mrt4],
      ['buildMrtAovWgsl(beauty/pickId(r32uint)/roughness)', mrtPick],
      ['HDRI_CUBE_MIP_WGSL', HDRI_CUBE_MIP_WGSL],
      ['HDRI_CUBE_FIS_PMREM_WGSL', HDRI_CUBE_FIS_PMREM_WGSL],
      ['HDRI_CUBE_L2_SH_WGSL', HDRI_CUBE_L2_SH_WGSL],
    ];

    for (const [name, wgsl] of shaders) {
      const res = await validateWgsl(wgsl);
      assert.equal(res.ok, true, `Naga 31.0.1 rejected ${name}:\n${res.error}`);
    }
  });

  it('2. CUBEMAP_FACES right-handed (det=+1) projection + Y-flip blit matches WebGPU faceDirCube to < 1e-6 on all 6 faces', () => {
    assert.equal(CUBEMAP_FACES.length, 6);
    const samples = [-0.8, 0, 0.8];

    for (let f = 0; f < 6; f++) {
      const { dir, up } = CUBEMAP_FACES[f];
      // Standard right-handed lookAt basis: right = cross(fwd, up), trueUp = cross(right, fwd)
      const fwd = vec3.normalize(dir);
      const right = vec3.normalize(vec3.cross(fwd, up));
      const trueUp = vec3.cross(right, fwd);

      // Verify right-handed orientation (`det([right, trueUp, -fwd]) == +1`) so CCW winding never flips!
      const det = vec3.dot(vec3.cross(right, trueUp), vec3.scale(fwd, -1));
      assert.ok(Math.abs(det - 1) < 1e-6, `Face ${f} must be right-handed (det=+1), got ${det}`);

      // Verify exact texel-direction match AFTER Y-flip blit (`srcY = size - 1 - dstY`):
      // At destination cubemap texel `(u, v)` (`u in [-1,+1]` left->right, `v in [-1,+1]` top->bottom):
      // Pre-flip render target sampled at `(dstX, size - 1 - dstY)` -> NDC `(ndcX = u, ndcY = +v)`!
      // Camera ray for NDC `(ndcX, ndcY)` with 90° FOV (`tan(45°) = 1`): `fwd + ndcX * right + ndcY * trueUp`.
      for (const u of samples) {
        for (const v of samples) {
          const ray = vec3.normalize([
            fwd[0] + u * right[0] + v * trueUp[0],
            fwd[1] + u * right[1] + v * trueUp[1],
            fwd[2] + u * right[2] + v * trueUp[2],
          ]);
          const expected = refFaceDirCube(f, u, v);
          const err = Math.hypot(ray[0] - expected[0], ray[1] - expected[1], ray[2] - expected[2]);
          assert.ok(err < 1e-6, `Face ${f} (${u}, ${v}) mismatch: got [${ray}], expected [${expected}], err=${err}`);
        }
      }
    }
  });

  it('3. Octahedral encoding round-trips octUvToDir(probeOctUv(d)) == d across both hemispheres (< 1e-6 error)', () => {
    const dirs = [];
    for (let iy = -4; iy <= 4; iy++) {
      for (let ix = -3; ix <= 3; ix++) {
        for (let iz = -3; iz <= 3; iz++) {
          if (ix === 0 && iy === 0 && iz === 0) continue;
          dirs.push(vec3.normalize([ix, iy * 0.7, iz]));
        }
      }
    }
    let maxErr = 0;
    for (const d of dirs) {
      const uv = refProbeOctUv(d);
      assert.ok(uv[0] >= -1e-6 && uv[0] <= 1 + 1e-6 && uv[1] >= -1e-6 && uv[1] <= 1 + 1e-6);
      const out = refOctUvToDir(uv);
      const err = Math.hypot(out[0] - d[0], out[1] - d[1], out[2] - d[2]);
      if (err > maxErr) maxErr = err;
    }
    assert.ok(maxErr < 1e-6, `Octahedral round-trip max error ${maxErr} exceeded 1e-6`);
  });

  it('4. validateMrtAttachments enforces WebGPU 1.0 limits (1..8 targets & <= maxColorAttachmentBytesPerSample) and runMrtRtt isolates renderer state', () => {
    const restoreGlobals = installWebGpuGlobals();
    try {
      const dev = createMockDevice({ maxColorAttachments: 8, maxColorAttachmentBytesPerSample: 32 });

      // 4x rgba16float = 32 B/sample -> exact WebGPU 1.0 baseline limit (VALID)
      const ok4 = validateMrtAttachments(dev, [
        { format: 'rgba16float', aov: 'beauty' },
        { format: 'rgba16float', aov: 'normal' },
        { format: 'rgba16float', aov: 'albedo' },
        { format: 'rgba16float', aov: 'depth' },
      ]);
      assert.equal(ok4.attachments.length, 4);
      assert.equal(ok4.totalBytesPerSample, 32);
      assert.equal(MRT_FORMAT_BPP.rgba16float, 8);

      // 5x rgba16float = 40 B/sample > 32 -> MUST throw RangeError
      assert.throws(() => validateMrtAttachments(dev, Array.from({ length: 5 }, () => ({ format: 'rgba16float' }))), RangeError);
      // 9x r8unorm > maxColorAttachments (8) -> MUST throw RangeError
      assert.throws(() => validateMrtAttachments(dev, Array.from({ length: 9 }, () => ({ format: 'r8unorm' }))), RangeError);
      // Empty list -> MUST throw RangeError
      assert.throws(() => validateMrtAttachments(dev, []), RangeError);

      // Behavioral test of runMrtRtt + runRtt dispatch + _aside state restoration
      const mainCam = { eye: [1, 2, 3], target: [0, 0, 0] };
      const rttCam = { eye: [10, 5, 10], target: [0, 1, 0] };
      const savedPose = new Float32Array([1, 2, 3, 4]);
      const savedSun0 = new Float32Array(16).fill(5);
      const savedSun1 = new Float32Array(16).fill(8);
      const savedSun = [savedSun0.slice(), savedSun1.slice()];
      const savedPrevVp = new Float64Array([9, 10, 11, 12]);
      let customDrawInfo = null;
      const r = {
        device: dev,
        initialized: true,
        disposed: false,
        deviceLost: false,
        _aside: false,
        _camera: mainCam,
        _lastPose: savedPose,
        _hasDepth: true,
        _taaIndex: 42,
        _sunMatrices: savedSun,
        _steadyViewProj: new Float32Array(16).fill(2),
        _prevViewProj64: savedPrevVp,
        _time: 12.5,
        _bg: { mainScene: { kind: 'bg' }, mi: { kind: 'bg' } },
        _bgl: { mainScene: { kind: 'bgl' }, mi: { kind: 'bgl' } },
        _pipes: { layouts: { mainScene: { kind: 'bgl' }, mi: { kind: 'bgl' } } },
        _world: {
          vertexBuffer: { kind: 'vb' },
          extraBuffer: { kind: 'eb' },
          indexBuffer: { kind: 'ib32' },
          indexBuffer16: { kind: 'ib16' },
          lists: {
            main: [{ n: 2, first: 0, sk: false, mesh: { count: 36, firstIndex: 0, baseVertex: 0, indexFormat: 'uint32' } }],
          },
        },
        _sync() {},
        _writeFrame(cam) { this._writtenCam = cam; },
      };

      const handle = runRtt(r, rttCam, 99.0, {
        width: 128,
        height: 64,
        depthTexture: true,
        colorAttachments: [
          { format: 'rgba16float', aov: 'beauty' },
          { format: 'rgba16float', aov: 'normal' },
          { format: 'rgba8unorm', aov: 'albedo' },
          { format: 'r32float', aov: 'depth' },
        ],
        draw(info) { customDrawInfo = info; },
      });

      // Verify full GpuRenderToTextureHandle contract
      assert.equal(handle.textures.length, 4);
      assert.equal(handle.views.length, 4);
      assert.equal(handle.texture, handle.textures[0]);
      assert.equal(handle.view, handle.views[0]);
      assert.ok(handle.depthTexture);
      assert.ok(handle.depthView);
      assert.deepEqual(handle.formats, ['rgba16float', 'rgba16float', 'rgba8unorm', 'r32float']);
      assert.ok(customDrawInfo && customDrawInfo.views.length === 4 && customDrawInfo.depthView === handle.depthView);
      assert.equal(dev._log.renderPasses.length, 1);
      assert.equal(dev._log.renderPasses[0].draws.length, 1);

      // Verify _aside isolation restored main renderer state bit-for-bit!
      assert.equal(r._aside, false);
      assert.equal(r._camera, mainCam);
      assert.equal(r._lastPose, savedPose);
      assert.equal(r._hasDepth, true);
      assert.equal(r._taaIndex, 42);
      assert.deepEqual(r._sunMatrices[0], savedSun0);
      assert.deepEqual(r._sunMatrices[1], savedSun1);
      assert.deepEqual(r._prevViewProj64, savedPrevVp);

      // Verify destroy/dispose frees all owned textures + depth texture
      handle.dispose();
      for (const t of handle.textures) assert.equal(t.destroyed, true);
      assert.equal(handle.depthTexture.destroyed, true);
    } finally {
      restoreGlobals();
    }
  });

  it('5. runRenderToCubemapOp captures 6 faces under 1 _aside guard, runs Y-flip + PMREM + SH, reuses opts.target, and restores excludeIds', async () => {
    const restoreGlobals = installWebGpuGlobals();
    try {
      const dev = createMockDevice();
      const hiddenRec = { id: 'mirrorSphere', visible: true, slot: 0 };
      const keptRec = { id: 'roomWalls', visible: true, slot: 1 };
      const recList = [hiddenRec, keptRec];
      const renderedCams = [];
      const mainCam = { eye: [0, 3, 8], target: [0, 0, 0] };

      let expectExcluded = true;
      const r = {
        device: dev,
        initialized: true,
        disposed: false,
        deviceLost: false,
        _aside: false,
        _camera: mainCam,
        _lastPose: { id: 'pose' },
        _hasDepth: true,
        _taaIndex: 7,
        _time: 1.5,
        _rteActive: false,
        _rteOrigin: new Float64Array(3),
        _sunMatrices: [new Float32Array(16), new Float32Array(16)],
        _steadyViewProj: new Float32Array(16),
        _world: {
          records: {
            find: (id) => recList.find((x) => x.id === id) ?? null,
            all: recList,
          },
          instances: { flush() {} },
          visibilityChanged(rec, vis) { rec.visible = vis; },
          scatter: [],
        },
        _writeFrame() {},
        render(cam, _t, opts) {
          assert.equal(this._aside, true, 'all 6 cubemap face renders must execute inside _aside=true');
          if (expectExcluded) assert.equal(hiddenRec.visible, false, 'excludeIds object must be hidden during face capture');
          assert.equal(keptRec.visible, true);
          renderedCams.push({ cam, opts });
        },
      };

      const cube = runRenderToCubemapOp(r, [2, 1.5, -4], 3.0, {
        size: 64,
        near: 0.1,
        far: 200,
        pmrem: true,
        computeSH: true,
        excludeIds: ['mirrorSphere'],
      });

      assert.equal(renderedCams.length, 6, 'must render exactly 6 cubemap faces');
      for (let f = 0; f < 6; f++) {
        assert.equal(renderedCams[f].cam.aspect, 1);
        assert.ok(Math.abs(renderedCams[f].cam.fovY - Math.PI * 0.5) < 1e-6);
        assert.deepEqual(renderedCams[f].cam.eye, [2, 1.5, -4]);
        assert.deepEqual(renderedCams[f].opts.viewport, [0, 0, 64, 64]);
      }
      // 6 Y-flip fullscreen blits + PMREM/SH compute dispatches
      assert.equal(dev._log.renderPasses.length, 6);
      assert.ok(dev._log.computeDispatches.length > 0, 'PMREM + SH must dispatch compute passes');
      assert.ok(cube.pmremTexture, 'pmremTexture must be produced');
      assert.equal(cube.texture, cube.pmremTexture, 'primary texture points to prefiltered PMREM');
      assert.ok(cube.shCoefficients instanceof Float32Array && cube.shCoefficients.length === 27);
      assert.ok(cube.shReady && typeof cube.shReady.then === 'function');
      await cube.shReady;

      // State restored after capture
      assert.equal(r._aside, false);
      assert.equal(r._camera, mainCam);
      assert.equal(r._taaIndex, 7);
      assert.equal(hiddenRec.visible, true, 'excludeIds visibility must be restored');

      // Second capture reusing `opts.target` reuses rawTexture + pmremTexture!
      expectExcluded = false;
      const texCountBefore = dev._log.textures.length;
      const cube2 = runRenderToCubemapOp(r, [2, 1.5, -4], 4.0, { size: 64, pmrem: true, target: cube });
      assert.equal(cube2.rawTexture, cube.rawTexture, 'opts.target must reuse rawTexture');
      assert.equal(cube2.pmremTexture, cube.pmremTexture, 'opts.target must reuse pmremTexture');
      // Only the temporary 1-face scratch texture should be allocated on reuse
      assert.equal(dev._log.textures.length - texCountBefore, 1);

      cube.destroy();
      assert.equal(cube.rawTexture.destroyed, true);
    } finally {
      restoreGlobals();
    }
  });

  it('6. LocalProbePool + LocalProbeCompositePass + Phase3Extension.configure(reflectionProbes) + bakeReflectionProbesOp wire end-to-end & capabilities().reflectionProbes === true', async () => {
    const restoreGlobals = installWebGpuGlobals();
    try {
      const dev = createMockDevice();

      // A. Capabilities flag flipped to true
      const caps = buildCapabilitiesOp({
        device: dev,
        _settings: { shadowSize: 2048, msaa: 1, ssao: false, ssgi: false },
        _enabledFeatures: new Set(),
        opts: { forceBaseline: false },
        _isMobileTbdr: false, _isTbdr: false, _hdrCanvas: false,
      }, [], 128);
      assert.equal(caps.reflectionProbes, true);

      // B. LocalProbePool RTE-shifted packing (64 B = 16 floats per probe)
      const pool = new LocalProbePool({ maxProbes: 4 });
      pool.addProbe({ id: 'lobby', center: [1000, 2, -500], boxMin: [995, 0, -505], boxMax: [1005, 5, -495], blendDistance: 1.5, intensity: 1.2 });
      assert.equal(pool.count, 1);
      const { f32: packed, count: pCount } = pool.packProbes([1000, 0, -500]);
      assert.equal(pCount, 1);
      assert.equal(packed.length, LOCAL_PROBE_STRIDE_FLOATS);
      // Relative center should be [0, 2, 0] after Float64 RTE shift!
      assert.ok(Math.abs(packed[0] - 0) < 1e-5 && Math.abs(packed[1] - 2) < 1e-5 && Math.abs(packed[2] - 0) < 1e-5);
      // Relative boxMin = [-5, 0, -5], blendDistance = 1.5, boxMax = [5, 5, 5], intensity = 1.2
      assert.ok(Math.abs(packed[4] - -5) < 1e-5 && Math.abs(packed[5] - 0) < 1e-5 && Math.abs(packed[6] - -5) < 1e-5);
      assert.ok(Math.abs(packed[7] - 1.5) < 1e-5);
      assert.ok(Math.abs(packed[8] - 5) < 1e-5 && Math.abs(packed[9] - 5) < 1e-5 && Math.abs(packed[10] - 5) < 1e-5);
      assert.ok(Math.abs(packed[11] - 1.2) < 1e-5);

      // BPCEM analytic ray test
      const corr = parallaxCorrectRay([0, 1, 0], vec3.normalize([1, 0, 0]), { boxMin: [-5, 0, -5], boxMax: [5, 5, 5], center: [0, 2.5, 0], blendDistance: 1 });
      assert.equal(corr.inside, true);
      assert.ok(corr.direction[0] > 0 && corr.direction[1] < 0, `ray from y=1 hitting x=+5 wall should point below probe center y=2.5, got [${corr.direction}]`);

      // C. Phase3Extension live wiring + bake + encodePostOpaque + clean disable
      let bakedCount = 0;
      const mockRenderer = {
        device: dev,
        initialized: true,
        disposed: false,
        deviceLost: false,
        _aside: false,
        _time: 0,
        _rteActive: false,
        _rteOrigin: new Float64Array(3),
        _writeFrame() {},
        render() { bakedCount++; },
      };
      const ext = new Phase3Extension({
        getDevice: () => dev,
        getRenderer: () => mockRenderer,
        getCaps: () => caps,
        getTargets: () => null,
        getScene: () => null,
        getWorld: () => null,
        getEnvironment: () => ({}),
        setExposure() {},
        requestMotionVectors() {},
        onExtTargetsChanged() {},
        onNeedsFrame() {},
      });
      assert.equal(ext.needsHdr, false, 'zero overhead when reflectionProbes is off');

      await ext.configure('reflectionProbes', [
        { id: 'roomA', center: [0, 1.5, 0], boxMin: [-4, 0, -4], boxMax: [4, 3, 4], size: 32 },
      ]);
      assert.equal(ext.needsHdr, true);
      assert.equal(ext.needsDepth, true);
      assert.equal(ext.needsOpaqueColor, true);
      assert.ok(ext.state.reflectionProbes && ext.state.reflectionProbes.pool.count === 1);

      const bakeRes = await bakeReflectionProbesOp(mockRenderer, ext.state.reflectionProbes, ['roomA']);
      assert.equal(bakeRes, 1, 'bakeReflectionProbesOp must report 1 baked probe');
      assert.ok(bakedCount >= 6, `baking 1 probe must render at least 6 cubemap faces, got ${bakedCount}`);
      assert.ok(ext.state.reflectionProbes.pass.probeEnvArray, 'octahedral 2d-array probe atlas created');

      // Encode composite pass onto rt.hv (0 extra Group 0 textures)
      const enc = dev.createCommandEncoder();
      mockRenderer._frameBuffer = dev.createBuffer({ size: 256, usage: 64 });
      const rt = {
        hv: dev.createTexture({ size: [64, 64, 1], format: 'rgba16float', usage: 16 }).createView(),
        odv: dev.createTexture({ size: [64, 64, 1], format: 'depth32float', usage: 4 }).createView(),
        ocv: dev.createTexture({ size: [64, 64, 1], format: 'rgba16float', usage: 4 }).createView(),
      };
      const passesBefore = dev._log.renderPasses.length;
      const calls = ext.encodePostOpaque(enc, mockRenderer, { depthView: rt.odv, opaqueView: rt.ocv, targetView: rt.hv, width: 64, height: 64 });
      assert.equal(calls, 1, 'encodePostOpaque must report 1 probe composite draw');
      assert.equal(dev._log.renderPasses.length, passesBefore + 1, 'LocalProbeCompositePass must encode 1 post-opaque render pass');

      // Standalone packCubemapToOctLayer & disable cleanup
      const dummyCube = dev.createTexture({ size: [32, 32, 6], mipLevelCount: 4, format: 'rgba16float', usage: 4 });
      packCubemapToOctLayer(dev, dummyCube.createView({ dimension: 'cube' }), 4, ext.state.reflectionProbes.pass.probeEnvArray, 0, 128, 5);
      await ext.configure('reflectionProbes', false);
      assert.equal(ext.state.reflectionProbes, null);
      assert.equal(ext.needsHdr, false);
    } finally {
      restoreGlobals();
    }
  });

  it('7. runUpdateMeshVertices partial slab slice, adjacent-vertex isolation, recomputeNormals, ensureWireframeIndices, & runSetClipPlanes', () => {
    const restoreGlobals = installWebGpuGlobals();
    try {
      const dev = createMockDevice();
      const bMesh = bevelBox(1, 1, 1, 0);
      const vCount = bMesh.positions.length / 3;
      const origPos = Float32Array.from(bMesh.positions);
      const rec = { id: 'hero', mesh: null, castShadow: true, visible: true };
      const entry = {
        source: bMesh,
        vertices: vCount,
        count: bMesh.indices.length,
        baseVertex: 100, // Simulates sitting AFTER mesh A [0..99] inside shared vertexBuffer!
        users: 1,
        bounds: bMesh.bounds,
      };
      rec.mesh = entry;
      const placed = [];
      const w = {
        device: dev,
        vertexBuffer: dev.createBuffer({ size: 4096 * 48, usage: 32 | 8 }),
        extraBuffer: dev.createBuffer({ size: 4096 * 16, usage: 32 | 8 | 128 }),
        indexBuffer: dev.createBuffer({ size: 4096 * 4, usage: 16 | 8 }),
        indices: {},
        indexUsage: 16 | 8,
        reserve: () => 64,
        put: (buf, off, data) => dev.queue.writeBuffer(buf, off, data),
        grown: (buf) => buf,
        records: {
          find: (id) => (id === 'hero' ? rec : null),
          byId: new Map([['hero', rec]]),
          all: [rec],
          [Symbol.iterator]: function* () { yield rec; },
        },
        meshes: new Map([[bMesh, entry]]),
        scatter: [],
        boundsDirty: false,
        cullDirty: false,
        bundlesDirty: false,
        shadowVersion: 1,
        placeRecord(x) { placed.push(x.id); },
      };
      const r = { device: dev, disposed: false, deviceLost: false, _world: w, opts: {}, _clipPlanes: [], _live: {} };

      // Partial slice update: ONLY vertices [4, 8) (4 vertices)
      const patchPos = new Float32Array(4 * 3);
      for (let i = 0; i < 4; i++) {
        patchPos[i * 3] = origPos[(4 + i) * 3] + 2.5;
        patchPos[i * 3 + 1] = origPos[(4 + i) * 3 + 1] + 1.0;
        patchPos[i * 3 + 2] = origPos[(4 + i) * 3 + 2];
      }
      const ok = runUpdateMeshVertices(r, 'hero', { positions: patchPos }, { startVertex: 4, vertexCount: 4 });
      assert.equal(ok, true);
      assert.equal(w.bundlesDirty, false, 'in-place vertex streaming must NOT invalidate GPURenderBundles');
      assert.equal(w.shadowVersion, 2, 'shadow caster deformation must bump shadowVersion');
      assert.deepEqual(placed, ['hero']);

      // Verify exact GPU byte offset = (baseVertex + startVertex) * 48 = 104 * 48 = 4992 and byteLength = 4 * 48 = 192!
      const vWrite = dev._log.writes.find((wr) => wr.buf === w.vertexBuffer);
      assert.ok(vWrite, 'must write to shared vertexBuffer');
      assert.equal(vWrite.byteOffset, (100 + 4) * 48);
      assert.equal(vWrite.byteLength, 4 * 48);

      // Verify adjacent vertices [0..3] and [8..vCount-1] are bit-for-bit untouched!
      for (let v = 0; v < vCount; v++) {
        if (v >= 4 && v < 8) {
          assert.ok(Math.abs(bMesh.positions[v * 3] - (origPos[v * 3] + 2.5)) < 1e-6);
        } else {
          assert.equal(bMesh.positions[v * 3], origPos[v * 3], `vertex ${v} outside slice must remain untouched`);
          assert.equal(bMesh.positions[v * 3 + 1], origPos[v * 3 + 1]);
          assert.equal(bMesh.positions[v * 3 + 2], origPos[v * 3 + 2]);
        }
      }

      // recomputeNormals widens upload cleanly to full mesh
      const okN = runUpdateMeshVertices(r, 'hero', { positions: patchPos }, { startVertex: 4, vertexCount: 4, recomputeNormals: true });
      assert.equal(okN, true);
      const lastVWrite = dev._log.writes.filter((wr) => wr.buf === w.vertexBuffer).at(-1);
      assert.equal(lastVWrite.byteOffset, 100 * 48);
      assert.equal(lastVWrite.byteLength, vCount * 48);

      // Unique-edge wireframe extraction on a 12-triangle box:
      // 6 faces * 5 unique index-pair edges per face (4 border + 1 shared diagonal) = 30 edges -> 60 indices, zero duplicates!
      const wireCount = ensureWireframeIndices(w, entry);
      assert.equal(wireCount, 60, '12-tri split-normal box must produce exact 30 unique edges (60 indices)');
      assert.equal(entry.wireCount, 60);
      assert.equal(entry.wireFirstIndex, 64);

      // runSetClipPlanes normalization + 6-plane clamp
      const planes = runSetClipPlanes(r, [
        [0, 2, 0, -4],
        { normal: [3, 4, 0], constant: 5 },
        [1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1], [-1, 0, 0, 1], [0, -1, 0, 1], // 7th plane clamped
      ]);
      assert.equal(planes.length, 6, 'clipPlanes must clamp to WebGPU/FrameUniforms limit of 6');
      assert.ok(Math.abs(planes[0][1] - 1) < 1e-6 && Math.abs(planes[0][3] - -2) < 1e-6, 'plane must be normalized including constant');
      assert.ok(Math.abs(planes[1][0] - 0.6) < 1e-6 && Math.abs(planes[1][1] - 0.8) < 1e-6 && Math.abs(planes[1][3] - 1) < 1e-6);
    } finally {
      restoreGlobals();
    }
  });

  it('8. mountViewer exposes all Wave 5 methods cleanly on WebGPU fake-GPU harness without errors', async () => {
    installFakeGpu();
    const scene = createScene('studio');
    scene.add('cube', bevelBox(1, 1, 1, 0), { color: '#cc6633' });
    const viewer = await mountViewer(makeFakeCanvas(), scene, {
      preferredBackend: 'webgpu',
      strictBackend: true,
      continuous: false,
      autoFrame: false,
      interactive: false,
      camera: { eye: [0, 1.5, 4], target: [0, 0, 0] },
    });
    try {
      for (const fn of [
        'drawLines', 'drawPoints', 'addSprite', 'updateMeshVertices',
        'setClipPlanes', 'renderToCubemap', 'setReflectionProbes', 'bakeReflectionProbes',
      ]) {
        assert.equal(typeof viewer[fn], 'function', `viewer.${fn} must be a function`);
      }

      // Exercise Wave 5 viewer methods cleanly
      assert.doesNotThrow(() => viewer.drawPoints({ id: 'pts', positions: new Float32Array([0, 0, 0, 1, 1, 1]), size: 6, color: '#ffaa00' }));
      assert.doesNotThrow(() => viewer.addSprite('label', { pos: [0, 2, 0], scale: [1, 1], color: '#ffffff' }));
      assert.doesNotThrow(() => viewer.drawLines('wire', new Float32Array([0, 0, 0, 1, 0, 0, 1, 1, 0]), { color: '#00ffaa', width: 3, pairs: false }));
      assert.doesNotThrow(() => viewer.setClipPlanes([[0, -1, 0, 1]]));
      assert.doesNotThrow(() => viewer.setReflectionProbes([{ id: 'p0', center: [0, 1, 0], boxMin: [-3, 0, -3], boxMax: [3, 3, 3] }]));
    } finally {
      viewer.dispose();
    }
  });

  it('9. runPick passes r32uint pick passOpts (pick:true, pickLayout, depth32float, sampleCount:1) to r._draw and filters non-standard drawer pipe names from _pipes.start', async () => {
    const restoreGlobals = installWebGpuGlobals();
    try {
      const dev = createMockDevice();
      const startedPipes = [];
      let drawArgs = null;
      const pkLayout = { kind: 'bgl-pk' };
      const pickBuf = dev.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      new Uint32Array(pickBuf._data)[0] = 7;
      const mockR = {
        device: dev,
        width: 64,
        height: 64,
        _blocked: () => null,
        _sync() {},
        _pointCloud: { kind: 'pc' },
        _sprites: { kind: 'sp' },
        _ribbons: { kind: 'rib' },
        _pipes: {
          layouts: { pk: pkLayout, mainScene: { kind: 'bgl-main' } },
          async start(names) { startedPipes.push(...names); },
        },
        _rt: {
          pk: dev.createTexture({ size: [64, 64, 1], format: 'r32uint', usage: 16 | 1 }),
          pkv: { kind: 'pkv' },
          pd: dev.createTexture({ size: [64, 64, 1], format: 'depth32float', usage: 16 }),
          pdv: { kind: 'pdv' },
        },
        _bg: { pk: { kind: 'bg-pk' }, mainScene: { kind: 'bg-main' }, frameOnly: { kind: 'bg-frame' } },
        _pickBuffer: pickBuf,
        _world: {
          lists: {
            pick: [
              { pipe: 'pkO', n: 1 },
              { pipe: 'pPoint', n: 1, isPoint: true },
              { pipe: 'pSprite', n: 1, isSprite: true },
              { pipe: 'pLine', n: 1 },
            ],
          },
          scatter: [],
          picked: (id) => (id === 7 ? { id: 'hero_sprite' } : null),
        },
        _working: () => [],
        _draw(...args) { drawArgs = args; },
        _drawScatter() {},
        _hit: (_x, _y, id, found) => ({ hit: true, pickId: id, object: found }),
        _miss: () => ({ hit: false }),
      };
      const origEnc = dev.createCommandEncoder.bind(dev);
      dev.createCommandEncoder = (desc) => {
        const e = origEnc(desc);
        e.copyTextureToBuffer = () => {};
        return e;
      };

      const res = await runPick(mockR, 12, 18);
      assert.equal(res.hit, true);
      assert.equal(res.pickId, 7);
      assert.equal(res.object.id, 'hero_sprite');
      assert.deepEqual(startedPipes, ['pkO'], 'pPoint/pSprite/pLine must not be passed to _pipes.start');
      assert.ok(drawArgs, 'runPick must invoke r._draw');
      assert.equal(drawArgs[2], false, 'direct must be false');
      assert.equal(drawArgs[3], null, 'rttFormat must stay null so pkO/pkC use _pipes.use(p)');
      assert.equal(drawArgs[4], false, 'syncFallback must be false');
      assert.deepEqual(drawArgs[5], {
        pick: true,
        pickLayout: pkLayout,
        depthFormat: 'depth32float',
        sampleCount: 1,
      });
    } finally {
      restoreGlobals();
    }
  });
});
