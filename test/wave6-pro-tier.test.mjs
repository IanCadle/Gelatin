// Wave 6 Lane 6D — Real Behavioral, Mathematical, Fake-GPU & Live Rust Naga 31.0.1 Tests for B8:
//  - B8.1: GPU CDLOD / Clipmap Streaming Terrain (`terrain-cdlod.mjs` + `gpu/terrain-cdlod.mjs`)
//  - B8.2: Octahedral Impostor Baker & 2-Tri Barycentric Billboard Shader (`bake/impostor.mjs`)
//  - B8.3: Animation State Machine, 1D/2D Blend Trees & Cross-Skeleton Retargeting (`anim/graph.mjs`)
// ZERO string-grep tests!
import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

import { vec3 } from '../src/core/index.mjs';
import { FloatingOrigin64, PhysicsSector64 } from '../src/core/floating-origin.mjs';
import { sphere, bevelBox } from '../src/geom/index.mjs';
import { readHeightfield, sampleGround, GROUND } from '../src/sim/heightfield.mjs';
import { createSkeleton, createAnimationClip, createAnimationMixer } from '../src/anim/index.mjs';
import { quatFromAxisAngle, quatRotateVec3, mat4ToQuat } from '../src/anim/math.mjs';
import {
  CDLOD_TERRAIN_WGSL,
  CDLOD_TERRAIN_SHADOW_WGSL,
  buildCdlodGridBuffers,
  CdlodTerrainGpuPass,
} from '../src/gpu/terrain-cdlod.mjs';
import {
  createCdlodTerrain,
  selectCdlodPatches,
  evaluateCdlodVertexCpu,
  computeCdlodRanges,
} from '../src/world/terrain-cdlod.mjs';
import {
  IMPOSTOR_PACK_CELL_WGSL,
  IMPOSTOR_BILLBOARD_WGSL,
  octahedralDirToUv,
  octahedralUvToDir,
  octEncodeNormal,
  octDecodeNormal,
  computeOctahedralBlendWeights,
  bakeOctahedralImpostor,
  deserializeOctahedralImpostor,
  createImpostorMaterial,
  createImpostorQuadMesh,
  sampleOctahedralImpostorCpu,
} from '../src/bake/index.mjs';
import {
  evaluateBlend1D,
  evaluateBlend2D,
  createAnimationStateMachine,
  HUMANOID_SLOTS,
  normalizeBoneName,
  matchHumanoidBone,
  createRetargetMap,
  retargetPose,
  retargetClip,
} from '../src/anim/graph.mjs';

// ---------------------------------------------------------------------------
// Live Rust Naga 31.0.1 WGSL validator loader (sibling `@gelatin/three-bridge`)
// ---------------------------------------------------------------------------
const NAGA_LOADER_PATH = path.resolve(import.meta.dirname, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs');
let validateWgslSync = null;
if (fs.existsSync(NAGA_LOADER_PATH)) {
  const mod = await import(pathToFileURL(NAGA_LOADER_PATH).href);
  await mod.loadGlslBridge();
  validateWgslSync = mod.validateWgslSync;
}

function installWebGpuGlobals() {
  const prev = {
    GPUTextureUsage: globalThis.GPUTextureUsage,
    GPUBufferUsage: globalThis.GPUBufferUsage,
    GPUShaderStage: globalThis.GPUShaderStage,
  };
  globalThis.GPUTextureUsage ??= { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 };
  globalThis.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256 };
  globalThis.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
  return () => {
    for (const [k, v] of Object.entries(prev)) {
      if (v === undefined) delete globalThis[k];
      else globalThis[k] = v;
    }
  };
}

function createMockGpuRenderer() {
  const buffers = [];
  const textures = [];
  const texWrites = [];
  const bufWrites = [];
  const renderPasses = new Map();
  const shadowPasses = new Map();
  const computeDispatches = [];
  const mrtCalls = [];
  let rvtCfg = null;
  let vsmCfg = null;

  const device = {
    limits: { maxTextureDimension2D: 8192, maxColorAttachments: 8, maxColorAttachmentBytesPerSample: 32 },
    createBuffer(desc) {
      const b = { ...desc, destroyed: false, destroy() { b.destroyed = true; } };
      buffers.push(b);
      return b;
    },
    createTexture(desc) {
      const t = {
        ...desc,
        width: desc.size[0],
        height: desc.size[1],
        layers: desc.size[2] ?? 1,
        destroyed: false,
        createView(vDesc = {}) { return { texture: t, ...vDesc }; },
        destroy() { t.destroyed = true; },
      };
      textures.push(t);
      return t;
    },
    createBindGroupLayout(desc) { return { kind: 'bgl', ...desc }; },
    createPipelineLayout(desc) { return { kind: 'pl', ...desc }; },
    createBindGroup(desc) { return { kind: 'bg', ...desc }; },
    createShaderModule(desc) { return { kind: 'shader', ...desc }; },
    createComputePipeline(desc) { return { kind: 'computePipe', ...desc }; },
    createCommandEncoder() {
      return {
        beginComputePass() {
          const rec = { pipe: null, bgs: [], dispatches: [] };
          computeDispatches.push(rec);
          return {
            setPipeline(p) { rec.pipe = p; },
            setBindGroup(i, bg) { rec.bgs[i] = bg; },
            dispatchWorkgroups(x, y, z) { rec.dispatches.push([x, y, z]); },
            end() {},
          };
        },
        finish() { return { kind: 'cmdBuf' }; },
      };
    },
    queue: {
      writeBuffer(buf, off, data) { bufWrites.push({ buf, off, byteLength: data.byteLength }); },
      writeTexture(dst, data, layout, size) { texWrites.push({ dst, byteLength: data.byteLength, layout, size }); },
      submit() {},
    },
  };

  const floatingOrigin = new FloatingOrigin64({ sectorSize: 256 });
  const renderer = {
    device,
    getFloatingOrigin: () => floatingOrigin,
    setRvt(cfg) { rvtCfg = cfg; return Promise.resolve(cfg); },
    setVsm(cfg) { vsmCfg = cfg; return Promise.resolve(cfg); },
    addRenderPass(desc) {
      const bgl = device.createBindGroupLayout({ entries: desc.bindGroupLayoutEntries ?? [] });
      const res = desc.createResources?.({ device, bindGroupLayout: bgl }) ?? {};
      renderPasses.set(desc.id, { desc, res });
      return { id: desc.id };
    },
    addShadowPass(desc) {
      const bgl = device.createBindGroupLayout({ entries: desc.bindGroupLayoutEntries ?? [] });
      const res = desc.createResources?.({ device, bindGroupLayout: bgl }) ?? {};
      shadowPasses.set(desc.id, { desc, res });
      return { id: desc.id };
    },
    removeCustomPass(id) {
      renderPasses.delete(id);
      shadowPasses.delete(id);
    },
    renderToTexture(cam, time, opts) {
      mrtCalls.push({ cam, time, opts });
      const views = (opts.colorAttachments ?? []).map((a, idx) => ({ aov: a.aov, format: a.format, idx }));
      let destroyed = false;
      return {
        views,
        textures: views,
        width: opts.width,
        height: opts.height,
        destroy() { destroyed = true; },
        get destroyed() { return destroyed; },
      };
    },
    _inspect: { buffers, textures, texWrites, bufWrites, renderPasses, shadowPasses, computeDispatches, mrtCalls, get rvtCfg() { return rvtCfg; }, get vsmCfg() { return vsmCfg; } },
  };
  return renderer;
}

// ============================================================================
// 0. Live Rust Naga 31.0.1 WGSL Validation (ALL Wave 6 B8 Shaders)
// ============================================================================
describe('Wave 6 B8 — Live Rust Naga 31.0.1 WGSL Validation', () => {
  it('validates CDLOD terrain render, shadow, impostor cell packer, and impostor billboard WGSL with 0 errors', (t) => {
    if (typeof validateWgslSync !== 'function') {
      t.skip('Sibling gelatin-three-bridge Naga 31.0.1 WASM validator not present');
      return;
    }
    const shaders = [
      ['CDLOD_TERRAIN_WGSL', CDLOD_TERRAIN_WGSL],
      ['CDLOD_TERRAIN_SHADOW_WGSL', CDLOD_TERRAIN_SHADOW_WGSL],
      ['IMPOSTOR_PACK_CELL_WGSL', IMPOSTOR_PACK_CELL_WGSL],
      ['IMPOSTOR_BILLBOARD_WGSL', IMPOSTOR_BILLBOARD_WGSL],
    ];
    for (const [name, wgsl] of shaders) {
      const res = validateWgslSync(wgsl);
      assert.equal(res.ok, true, `${name} failed Naga 31.0.1 validation:\n${res.error ?? JSON.stringify(res)}`);
    }
  });
});

// ============================================================================
// 1. B8.1 — CDLOD / Clipmap Streaming Terrain Tests
// ============================================================================
describe('Wave 6 B8.1 — GPU CDLOD / Clipmap Streaming Terrain', () => {
  it('preserves surface area & zero flipped triangles at all morph values [0..1] and adds outward patch skirts', () => {
    const tileRes = 17; // 16x16 quads (fast exact exhaustive verification)
    const grid = buildCdlodGridBuffers(tileRes);
    assert.equal(grid.surfaceVertexCount, tileRes * tileRes);
    assert.equal(grid.skirtVertexCount, 4 * tileRes);
    assert.equal(grid.vertexCount, tileRes * tileRes + 4 * tileRes);
    assert.equal(grid.surfaceIndexCount, (tileRes - 1) * (tileRes - 1) * 6);
    assert.equal(grid.skirtIndexCount, 4 * (tileRes - 1) * 6);
    assert.equal(grid.indexCount, grid.surfaceIndexCount + grid.skirtIndexCount);

    // Verify EVERY surface triangle has strictly positive CCW area in XZ for all morph in [0, 0.99],
    // and collapses into the exact parent (tileRes+1)/2 grid at morph = 1.0!
    for (const morph of [0, 0.25, 0.5, 0.75, 0.99, 1.0]) {
      let nonDegenerate = 0;
      let totalArea = 0;
      for (let i = 0; i < grid.surfaceIndexCount; i += 3) {
        const i0 = grid.indices[i], i1 = grid.indices[i + 1], i2 = grid.indices[i + 2];
        const mPos = (vi) => {
          const gx = grid.vertices[vi * 2], gz = grid.vertices[vi * 2 + 1];
          const sx = Math.floor(gx * 0.5) * 2, sz = Math.floor(gz * 0.5) * 2;
          return [gx + (sx - gx) * morph, gz + (sz - gz) * morph];
        };
        const [x0, z0] = mPos(i0);
        const [x1, z1] = mPos(i1);
        const [x2, z2] = mPos(i2);
        // Cross product Y of (p1-p0) x (p2-p0) = (z1-z0)*(x2-x0) - (x1-x0)*(z2-z0) (positive = +Y CCW)
        const area2 = (z1 - z0) * (x2 - x0) - (x1 - x0) * (z2 - z0);
        assert.ok(area2 >= -1e-9, `Flipped/CW triangle at morph=${morph}: area2=${area2}`);
        if (area2 > 1e-6) {
          nonDegenerate++;
          totalArea += area2 * 0.5;
        }
      }
      const expectedArea = (tileRes - 1) * (tileRes - 1);
      assert.ok(Math.abs(totalArea - expectedArea) < 1e-5, `Area conservation failed at morph=${morph}: got ${totalArea} vs ${expectedArea}`);
      if (morph < 1.0) {
        assert.equal(nonDegenerate, (tileRes - 1) * (tileRes - 1) * 2);
      } else {
        // At morph=1.0, collapses cleanly to exact parent coarse triangulation (half quads per side)
        const coarseQuads = (tileRes - 1) / 2;
        assert.equal(nonDegenerate, coarseQuads * coarseQuads * 2);
      }
    }

    // Verify Strugar seam property on a real LOD 0 -> LOD 1 boundary selected by `selectCdlodPatches`:
    const heightFn = (x, z) => 24 * Math.sin(x * 0.015) * Math.cos(z * 0.015) + 8 * Math.cos((x + z) * 0.03);
    const camPos64 = [0, 30, 0];
    const sel = selectCdlodPatches({
      camPos64,
      worldSize: 4096,
      lodLevels: 5,
      morphStartRatio: 0.68,
    });
    assert.ok(sel.patches.length > 4 && sel.patches.length < 256, `Expected compact quadtree selection, got ${sel.patches.length}`);

    // Find a LOD 0 patch directly adjacent to a LOD 1 patch on its +X edge
    const lod0 = sel.patches.filter((p) => p.lod === 0);
    const lod1 = sel.patches.filter((p) => p.lod === 1);
    assert.ok(lod0.length > 0 && lod1.length > 0, 'Selection must include both LOD 0 and LOD 1 rings');

    let seamChecked = 0;
    for (const p0 of lod0) {
      const rightEdgeX = p0.originX64 + p0.size;
      const neighbor = lod1.find((p1) =>
        Math.abs(p1.originX64 - rightEdgeX) < 1e-6
        && p0.originZ64 >= p1.originZ64 - 1e-6
        && p0.originZ64 + p0.size <= p1.originZ64 + p1.size + 1e-6,
      );
      if (!neighbor) continue;
      // Along the shared boundary `gridX = tileRes - 1`, every vertex on p0 MUST reach morph = 1.0
      // so odd boundary vertices collapse onto even vertices that match p1's exact left-edge vertices!
      for (let gz = 0; gz < tileRes; gz++) {
        const vFine = evaluateCdlodVertexCpu(tileRes - 1, gz, p0, camPos64, heightFn, tileRes);
        assert.ok(vFine.morph > 0.999, `Boundary vertex at gz=${gz} must be fully morphed (morph=${vFine.morph})`);
        // Even gz matches an exact coarse grid vertex on neighbor!
        const evenGz = Math.floor(gz * 0.5) * 2;
        const expectedZ = p0.originZ64 + (evenGz / (tileRes - 1)) * p0.size;
        const expectedY = heightFn(rightEdgeX, expectedZ);
        assert.ok(Math.abs(vFine.x - rightEdgeX) < 1e-6);
        assert.ok(Math.abs(vFine.z - expectedZ) < 1e-6);
        assert.ok(Math.abs(vFine.y - expectedY) < 1e-6, 'Zero vertical crack along LOD seam');
      }
      seamChecked++;
    }
    assert.ok(seamChecked > 0, 'Must verify at least one live LOD 0 <-> LOD 1 boundary seam');
  });

  it('operates accurately at 10,000 km FloatingOrigin64 coordinates, syncs with PhysicsSector64, supports sculpting & Fake-GPU RVT/VSM passes', async () => {
    const restore = installWebGpuGlobals();
    try {
      const renderer = createMockGpuRenderer();
      const baseOriginX = 10_000_000;
      const baseOriginZ = -5_000_000;
      const mountainFn = (x, z) => {
        const lx = x - baseOriginX;
        const lz = z - baseOriginZ;
        return 40 * Math.sin(lx * 0.008) * Math.cos(lz * 0.008) + 120;
      };

      const terrain = createCdlodTerrain(renderer, {
        id: 'alpine-terrain',
        worldSize: 4096,
        origin: [baseOriginX - 2048, baseOriginZ - 2048],
        tileResolution: 33,
        lodLevels: 5,
        heightSource: { sample: mountainFn },
        holeSource: (x, z) => Math.hypot(x - (baseOriginX + 50), z - (baseOriginZ + 50)) < 4,
        rvt: { baseTileMeters: 0.125 },
        vsm: true,
        castShadow: true,
      });
      await terrain.whenReady();

      assert.ok(renderer._inspect.rvtCfg !== null, 'RVT option must auto-enable renderer.setRvt');
      assert.equal(renderer._inspect.vsmCfg, true, 'VSM option must auto-enable renderer.setVsm');
      assert.equal(renderer._inspect.renderPasses.size, 1, 'Must register CDLOD render pass');
      assert.equal(renderer._inspect.shadowPasses.size, 1, 'Must register CDLOD shadow pass');

      // Update camera at 10,000 km world coordinates
      const cam64 = [baseOriginX + 12.5, 165, baseOriginZ - 8.25];
      const frame = terrain.update(cam64);
      assert.ok(frame.patchCount >= 4, `Expected visible terrain patches, got ${frame.patchCount}`);
      assert.ok(frame.residentTiles >= 1);

      // Verify FloatingOrigin64 rebased cleanly near 10,000 km
      assert.ok(Math.abs(frame.rteOrigin64[0] - baseOriginX) <= 256, 'RTE origin must track 10,000 km X sector');
      assert.ok(Math.abs(frame.rteOrigin64[2] - baseOriginZ) <= 256, 'RTE origin must track -5,000 km Z sector');

      // Verify getHeightAt matches analytic surface within < 2 cm (< 0.02 m) and syncs with PhysicsSector64 / sim heightfield
      const px = baseOriginX + 12.5;
      const pz = baseOriginZ - 8.25;
      const hGot = terrain.getHeightAt(px, pz);
      const hExact = mountainFn(px, pz);
      assert.ok(Math.abs(hGot - hExact) < 0.02, `Height error ${Math.abs(hGot - hExact)} m must be < 2 cm`);
      assert.equal(terrain.isHoleAt(baseOriginX + 50, baseOriginZ + 50), true, 'Carved hole must be reported');

      const physSec = new PhysicsSector64({ sectorSize: 1024 });
      physSec.updateFocus(cam64);
      const hfDesc = terrain.getHeightfieldDescriptor(px, pz, 128, 33, physSec);
      const field = readHeightfield(hfDesc, 'cdlod-physics');
      const localP = physSec.worldToPhysics([px, hGot, pz]);
      assert.equal(sampleGround(field, localP[0], localP[2]), true);
      assert.ok(Math.abs(GROUND[0] - hGot) < 0.02, 'PhysicsSector64 heightfield must match CDLOD getHeightAt within < 2 cm');

      // Verify live brush sculpting streams ONLY dirty sub-rects via queue.writeTexture without reallocating atlas
      const texCountBefore = renderer._inspect.textures.length;
      const writesBefore = renderer._inspect.texWrites.length;
      const hBeforeSculpt = terrain.getHeightAt(px, pz);
      const touched = terrain.setBrushHeight(px, pz, 20, (cur, dist01) => cur + (1 - dist01) * 15);
      assert.ok(touched >= 1, 'Sculpt brush must update overlapping resident tile(s)');
      assert.equal(renderer._inspect.textures.length, texCountBefore, 'Sculpting must NOT reallocate heightAtlas');
      assert.ok(renderer._inspect.texWrites.length > writesBefore, 'Sculpting must stream dirty sub-rect via writeTexture');
      const hAfterSculpt = terrain.getHeightAt(px, pz);
      assert.ok(hAfterSculpt > hBeforeSculpt + 10, `Expected sculpted height boost (+10..15m across 8m cell), got delta ${hAfterSculpt - hBeforeSculpt}`);

      // Verify render & shadow pass draw callbacks issue instanced drawIndexed cleanly
      const draws = [];
      const mockPass = {
        setBindGroup() {},
        setVertexBuffer() {},
        setIndexBuffer() {},
        drawIndexed(ic, inst) { draws.push({ ic, inst }); },
      };
      for (const p of renderer._inspect.renderPasses.values()) p.desc.draw(mockPass);
      for (const p of renderer._inspect.shadowPasses.values()) p.desc.draw(mockPass);
      assert.equal(draws.length, 2, 'Both render and shadow passes must draw');
      assert.equal(draws[0].inst, frame.patchCount);
      assert.equal(draws[1].inst, frame.patchCount);

      // Verify WorldStreamer hooks produce valid height chunks
      const hooks = terrain.createStreamerHooks();
      const chunk = await hooks.generateChunk({ cx: 0, cz: 0, lod: 0 });
      assert.equal(chunk.heights.length, 33 * 33);
      assert.equal(chunk.byteLength, 33 * 33 * 4);

      terrain.dispose();
      assert.equal(renderer._inspect.renderPasses.size, 0, 'dispose must remove render pass');
      assert.equal(renderer._inspect.shadowPasses.size, 0, 'dispose must remove shadow pass');
    } finally {
      restore();
    }
  });
});

// ============================================================================
// 2. B8.2 — Octahedral Impostor Baker & Runtime Renderer Tests
// ============================================================================
describe('Wave 6 B8.2 — Octahedral Impostor Baker & 3-Cell Barycentric Shader', () => {
  it('round-trips hemispherical & full octahedral projections and maintains C0/C1 simplex weights across 360° orbit', () => {
    for (const hemi of [true, false]) {
      for (let i = 0; i < 64; i++) {
        const phi = (i / 64) * Math.PI * 2;
        const theta = hemi ? ((i % 8) / 8) * (Math.PI * 0.48) : ((i % 16) / 15) * Math.PI * 0.96 + 0.02;
        const d = [Math.sin(theta) * Math.cos(phi), Math.cos(theta), Math.sin(theta) * Math.sin(phi)];
        const uv = octahedralDirToUv(d, hemi);
        assert.ok(uv[0] >= 0 && uv[0] <= 1 && uv[1] >= 0 && uv[1] <= 1);
        const back = octahedralUvToDir(uv[0], uv[1], hemi);
        const dot = d[0] * back[0] + d[1] * back[1] + d[2] * back[2];
        assert.ok(dot > 0.99999, `Octahedral round-trip failed (hemi=${hemi}): dot=${dot}`);
      }
    }

    // Verify 3-cell barycentric partition of unity & exact grid-node recovery
    const grid = 8;
    const invG = 1 / (grid - 1);
    for (let gy = 0; gy < grid; gy++) {
      for (let gx = 0; gx < grid; gx++) {
        const dir = octahedralUvToDir(gx * invG, gy * invG, true);
        const bw = computeOctahedralBlendWeights(dir, grid, true);
        const sum = bw.weights[0] + bw.weights[1] + bw.weights[2];
        assert.ok(Math.abs(sum - 1) < 1e-6);
        assert.ok(bw.weights.every((w) => w >= -1e-6));
        const maxW = Math.max(...bw.weights);
        assert.ok(maxW > 0.999, `Exact grid direction (${gx},${gy}) should have weight 1, got ${maxW}`);
      }
    }
  });

  it('bakes 3D mesh impostor atlas matching silhouette & RGB across 4 intermediate orbit azimuths (PSNR > 24 dB, zero popping) and serializes cleanly', async () => {
    const mesh = sphere(1.0, 24, 16);
    const mat = { color: [0.25, 0.72, 0.34], roughness: 0.6 };
    const asset = await bakeOctahedralImpostor(null, { mesh, material: mat }, {
      grid: 8,
      tileSize: 32,
      hemi: true,
      padding: 1,
    });

    assert.equal(asset.grid, 8);
    assert.equal(asset.tileSize, 32);
    assert.equal(asset.atlasSize, 256);
    assert.ok(Math.abs(asset.radius - 1.0) < 0.05);
    assert.ok(asset.albedoAlphaData instanceof Uint8Array);
    assert.ok(asset.normalDepthData instanceof Uint8Array);

    // Evaluate across 4 intermediate non-grid azimuths (22.5°, 112.5°, 202.5°, 292.5°) at elevation 25°:
    // For a unit sphere of color [0.25, 0.72, 0.34], exact orthographic reference at quad UV (u, v) is:
    // inside circle r = hypot(2u-1, 2v-1) < 0.96 -> opaque color [0.25, 0.72, 0.34], outside r > 1.04 -> alpha 0.
    const elev = 25 * Math.PI / 180;
    const azimuths = [22.5, 112.5, 202.5, 292.5];
    const sampleN = 16;
    for (const azDeg of azimuths) {
      const az = azDeg * Math.PI / 180;
      const viewDir = [Math.cos(elev) * Math.cos(az), Math.sin(elev), Math.cos(elev) * Math.sin(az)];
      let mse = 0;
      let count = 0;
      let interiorHits = 0;
      let interiorTotal = 0;
      let exteriorMisses = 0;
      let exteriorTotal = 0;

      for (let py = 0; py < sampleN; py++) {
        for (let px = 0; px < sampleN; px++) {
          const u = (px + 0.5) / sampleN;
          const v = (py + 0.5) / sampleN;
          const rad = Math.hypot(u * 2 - 1, v * 2 - 1);
          const s = sampleOctahedralImpostorCpu(asset, viewDir, [u, v], { parallaxStrength: 0.04 });
          if (rad < 0.85) {
            interiorTotal++;
            if (s.alpha > 0.85) interiorHits++;
            const dr = s.albedo[0] - mat.color[0];
            const dg = s.albedo[1] - mat.color[1];
            const db = s.albedo[2] - mat.color[2];
            mse += (dr * dr + dg * dg + db * db) / 3;
            count++;
          } else if (rad > 1.08) {
            exteriorTotal++;
            if (s.alpha < 0.1) exteriorMisses++;
          }
        }
      }
      const psnr = mse > 1e-10 ? 10 * Math.log10(1 / (mse / count)) : 99;
      assert.ok(psnr > 24, `Azimuth ${azDeg}° PSNR ${psnr.toFixed(1)} dB must exceed 24 dB`);
      assert.ok(interiorHits / interiorTotal > 0.95, `Interior silhouette coverage too low at ${azDeg}°`);
      assert.ok(exteriorMisses / exteriorTotal > 0.95, `Exterior alpha cutout bleed at ${azDeg}°`);
    }

    // Verify smooth orbit continuity (zero popping across 36 small azimuth steps)
    let maxStepDelta = 0;
    let prevSample = null;
    for (let step = 0; step <= 36; step++) {
      const az = (step / 36) * Math.PI * 2;
      const vd = [Math.cos(elev) * Math.cos(az), Math.sin(elev), Math.cos(elev) * Math.sin(az)];
      const cur = sampleOctahedralImpostorCpu(asset, vd, [0.5, 0.5]);
      if (prevSample) {
        const d = Math.hypot(
          cur.albedo[0] - prevSample.albedo[0],
          cur.albedo[1] - prevSample.albedo[1],
          cur.albedo[2] - prevSample.albedo[2],
          cur.alpha - prevSample.alpha,
        );
        if (d > maxStepDelta) maxStepDelta = d;
      }
      prevSample = cur;
    }
    assert.ok(maxStepDelta < 0.05, `Expected smooth orbit without popping, maxStepDelta=${maxStepDelta}`);

    // Verify quad mesh, material descriptor, and binary serialization round-trip
    const quad = createImpostorQuadMesh(asset);
    assert.equal(quad.vertexCount, 4);
    assert.equal(quad.indexCount, 6);
    const impMat = createImpostorMaterial(asset, { lodFade: 0.75, hashedAlpha: true });
    assert.equal(impMat.hashedAlpha, true);
    assert.equal(impMat.billboard, true);
    assert.equal(impMat.lodFade, 0.75);

    const blob = asset.serialize();
    const restored = deserializeOctahedralImpostor(blob);
    assert.equal(restored.grid, asset.grid);
    assert.equal(restored.atlasSize, asset.atlasSize);
    assert.deepEqual(restored.albedoAlphaData, asset.albedoAlphaData);
  });

  it('captures via Wave 5 MRT renderToTexture + compute cell packer on live WebGPU renderer', async () => {
    const restore = installWebGpuGlobals();
    try {
      const renderer = createMockGpuRenderer();
      const scene = { objects: [{ id: 'tree', mesh: bevelBox(1, 2, 1, 0.05), material: { color: '#338844' } }] };
      const asset = await bakeOctahedralImpostor(renderer, scene, { grid: 4, tileSize: 32, hemi: true, includeDepth: true });
      assert.equal(asset.captureMode, 'mrt-gpu');
      assert.equal(asset.mrtCalls, 16, '4x4 grid must invoke Wave 5 MRT renderToTexture 16 times');
      assert.equal(renderer._inspect.mrtCalls.length, 16);
      assert.equal(renderer._inspect.computeDispatches.length, 16, 'Must pack all 16 MRT cells via compute pass');
      const firstAtt = renderer._inspect.mrtCalls[0].opts.colorAttachments;
      assert.deepEqual(firstAtt.map((a) => a.aov), ['albedo', 'normal', 'depth']);
      asset.destroy();
      assert.equal(asset.albedoAlphaTex, null);
      assert.equal(asset.normalDepthTex, null);
    } finally {
      restore();
    }
  });
});

// ============================================================================
// 3. B8.3 — Animation State Machine, 1D/2D Blend Trees & Cross-Skeleton Retargeting
// ============================================================================
describe('Wave 6 B8.3 — Animation State Machine, 1D/2D Blend Trees & Retargeting', () => {
  function makeTestLocomotionSetup() {
    const skel = createSkeleton([
      { name: 'Hips', parent: -1, pos: [0, 1, 0] },
      { name: 'Spine', parent: 0, pos: [0, 0.3, 0] },
      { name: 'RightArm', parent: 1, pos: [0.3, 0.2, 0] },
    ]);
    const makeRotClip = (name, angleRad, duration = 1.0, joint = 'Spine', axis = [1, 0, 0]) => {
      const q0 = quatFromAxisAngle(axis, angleRad);
      const q1 = quatFromAxisAngle(axis, angleRad);
      return createAnimationClip(name, [{
        target: joint,
        path: 'rotation',
        times: new Float32Array([0, duration]),
        values: new Float32Array([...q0, ...q1]),
      }]);
    };
    const mixer = createAnimationMixer(skel);
    mixer.addClip(makeRotClip('idle', 0.0, 1.0));
    mixer.addClip(makeRotClip('walk_f', 0.3, 1.0));
    mixer.addClip(makeRotClip('run_f', 0.9, 0.5));
    mixer.addClip(makeRotClip('strafe_l', -0.4, 0.8, 'Spine', [0, 0, 1]));
    mixer.addClip(makeRotClip('strafe_r', 0.4, 0.8, 'Spine', [0, 0, 1]));
    mixer.addClip(makeRotClip('jump_up', -0.6, 0.6));
    mixer.addClip(makeRotClip('wave', 1.1, 0.5, 'RightArm', [0, 0, 1]));
    return { skel, mixer };
  }

  it('evaluates 1D binary-search & 2D Johansen gradient-band blend trees with C1 continuity and phase sync', () => {
    // 1D binary search
    const th = new Float32Array([0, 1.5, 5.0]);
    const w1 = new Float32Array(3);
    evaluateBlend1D(th, -1, w1);
    assert.deepEqual([...w1], [1, 0, 0]);
    evaluateBlend1D(th, 0.75, w1);
    assert.ok(Math.abs(w1[0] - 0.5) < 1e-6 && Math.abs(w1[1] - 0.5) < 1e-6 && w1[2] === 0);
    evaluateBlend1D(th, 3.25, w1);
    assert.ok(w1[0] === 0 && Math.abs(w1[1] - 0.5) < 1e-6 && Math.abs(w1[2] - 0.5) < 1e-6);

    // 2D Johansen directional & cartesian exact interpolation + partition of unity + smooth sweep
    const px = new Float32Array([0, 0, 0, -2, 2]);
    const py = new Float32Array([0, 1.5, 5.0, 0, 0]);
    const w2 = new Float32Array(5);

    for (const mode of ['freeform-directional', 'freeform-cartesian']) {
      // Exact interpolation at every sample point
      for (let i = 0; i < 5; i++) {
        evaluateBlend2D(px, py, px[i], py[i], mode, w2);
        assert.ok(Math.abs(w2[i] - 1) < 1e-5, `${mode} sample[${i}] must have weight 1, got ${w2[i]}`);
        const sum = w2.reduce((a, b) => a + b, 0);
        assert.ok(Math.abs(sum - 1) < 1e-5);
      }

      // Sweep speed 0 -> 5 smoothly: zero discontinuities!
      let prev = null;
      let maxJump = 0;
      for (let s = 0; s <= 50; s++) {
        const y = (s / 50) * 5.0;
        evaluateBlend2D(px, py, 0, y, mode, w2);
        const sum = w2.reduce((a, b) => a + b, 0);
        assert.ok(Math.abs(sum - 1) < 1e-5);
        if (prev) {
          let jump = 0;
          for (let k = 0; k < 5; k++) jump = Math.max(jump, Math.abs(w2[k] - prev[k]));
          if (jump > maxJump) maxJump = jump;
        }
        prev = Float32Array.from(w2);
      }
      assert.ok(maxJump < 0.08, `${mode} sweep must be continuous without jumps (maxJump=${maxJump})`);
    }

    // Live state machine with 2D blend tree + foot-cycle phase sync + joint angle continuity
    const { skel, mixer } = makeTestLocomotionSetup();
    const fsm = createAnimationStateMachine(mixer, {
      params: { speed: 0, strafe: 0, grounded: true, jump: 'trigger' },
      layers: [{
        name: 'base',
        weight: 1,
        blendMode: 'override',
        initial: 'locomotion',
        states: {
          locomotion: {
            type: 'blend2D',
            mode: 'freeform-directional',
            paramX: 'strafe',
            paramY: 'speed',
            nodes: [
              { clip: 'idle', pos: [0, 0] },
              { clip: 'walk_f', pos: [0, 1.5] },
              { clip: 'run_f', pos: [0, 5.0] },
              { clip: 'strafe_l', pos: [-2.0, 0] },
              { clip: 'strafe_r', pos: [2.0, 0] },
            ],
            syncPhase: true,
          },
          jump: { type: 'clip', clip: 'jump_up', loop: false },
        },
        transitions: [
          { from: '*', to: 'jump', when: (p) => p.jump, duration: 0.12, fadeMode: 'inertial' },
          { from: 'jump', to: 'locomotion', exitTime: 0.85, when: (p) => p.grounded, duration: 0.18, fadeMode: 'inertial' },
        ],
      }],
    });

    // Sweep speed 0 -> 5 and check monotonic smooth pitch on Spine joint (zero discontinuities)
    const angles = [];
    for (let s = 0; s <= 20; s++) {
      fsm.setParam('speed', (s / 20) * 5.0);
      fsm.update(1 / 60);
      const qx = skel.localRot[4];
      const qw = skel.localRot[7];
      const pitch = 2 * Math.atan2(qx, qw);
      angles.push(pitch);
    }
    assert.ok(angles[0] < 0.02, `Idle pitch near 0, got ${angles[0]}`);
    assert.ok(angles[angles.length - 1] > 0.85, `Run pitch near 0.9 rad, got ${angles[angles.length - 1]}`);
    for (let i = 1; i < angles.length; i++) {
      assert.ok(angles[i] >= angles[i - 1] - 1e-3, `Spine angle must increase smoothly without reversal at step ${i}`);
      assert.ok(Math.abs(angles[i] - angles[i - 1]) < 0.15, `Discontinuous jump detected at step ${i}`);
    }

    // Verify foot-cycle phase synchronization between walk_f (1.0s) and run_f (0.5s) at midpoint speed=3.25
    fsm.setParam('speed', 3.25);
    for (let f = 0; f < 30; f++) fsm.update(1 / 60);
    const walkAct = mixer.getAction('walk_f');
    const runAct = mixer.getAction('run_f');
    const walkPhase = (walkAct.time / walkAct.clip.duration) % 1;
    const runPhase = (runAct.time / runAct.clip.duration) % 1;
    const phaseDiff = Math.min(Math.abs(walkPhase - runPhase), 1 - Math.abs(walkPhase - runPhase));
    assert.ok(phaseDiff < 0.02, `Foot-cycle phase sync drifted: walk=${walkPhase.toFixed(4)} vs run=${runPhase.toFixed(4)}`);
  });

  it('handles auto-resetting triggers, anyState, exitTime guards, Bollo inertialization, callbacks, and additive masked layers', () => {
    const { skel, mixer } = makeTestLocomotionSetup();
    const events = [];
    const armMask = ['RightArm'];

    const fsm = createAnimationStateMachine(mixer, {
      params: { grounded: true, jump: 'trigger', waving: false },
      layers: [
        {
          name: 'base',
          weight: 1,
          blendMode: 'override',
          initial: 'idle',
          onStateEnter: (e) => events.push(`enter:${e.layer}:${e.state}`),
          onStateExit: (e) => events.push(`exit:${e.layer}:${e.state}`),
          states: {
            idle: { type: 'clip', clip: 'idle', loop: true },
            jump: { type: 'clip', clip: 'jump_up', loop: false },
          },
          transitions: [
            { from: '*', to: 'jump', when: (p) => p.jump, duration: 0.15, fadeMode: 'inertial' },
            { from: 'jump', to: 'idle', exitTime: 0.85, when: (p) => p.grounded, duration: 0.15, fadeMode: 'inertial' },
          ],
        },
        {
          name: 'upper',
          weight: 1,
          blendMode: 'additive',
          boneMask: armMask,
          initial: 'none',
          states: {
            none: { type: 'clip', clip: 'idle', loop: true },
            wave: { type: 'clip', clip: 'wave', loop: true },
          },
          transitions: [
            { from: 'none', to: 'wave', when: (p) => p.waving, duration: 0.05, fadeMode: 'crossfade' },
            { from: 'wave', to: 'none', when: (p) => !p.waving, duration: 0.05, fadeMode: 'crossfade' },
          ],
        },
      ],
    });

    assert.equal(fsm.getState('base'), 'idle');
    fsm.update(0.05);
    fsm.trigger('jump');
    assert.equal(fsm.getParam('jump'), true);
    fsm.update(0.05);
    assert.equal(fsm.getState('base'), 'jump', 'anyState trigger must enter jump');
    assert.equal(fsm.getParam('jump'), false, 'trigger param must auto-reset once consumed');
    assert.equal(mixer.isInertializing, true, 'fadeMode: inertial must trigger Bollo inertialization');

    // Step only 0.2s (< 0.85 * 0.6s = 0.51s): exitTime must guard against early return even though grounded=true
    fsm.update(0.2);
    assert.equal(fsm.getState('base'), 'jump', 'exitTime 0.85 must hold jump state before 85% completion');

    // Step past 0.85 * 0.6s -> transitions back to idle
    fsm.update(0.4);
    fsm.update(0.02);
    assert.equal(fsm.getState('base'), 'idle', 'Must exit jump after exitTime >= 0.85 and grounded=true');
    assert.ok(events.includes('exit:base:idle') && events.includes('enter:base:jump') && events.includes('exit:base:jump'));

    // Additive bone-masked upper layer waves RightArm without disturbing Spine
    fsm.setParam('waving', true);
    fsm.update(0.1);
    const armZ = skel.localRot[8 + 2]; // RightArm qz
    assert.ok(Math.abs(armZ) > 0.35, `Additive masked RightArm should wave (qz=${armZ})`);
  });

  it('matches humanoid bones across Mixamo, VRM, ReadyPlayerMe, UE4/UE5, Unity & Rigify', () => {
    assert.equal(HUMANOID_SLOTS.length, 55);
    const cases = [
      ['mixamorig:Hips', 'hips'],
      ['mixamorig:LeftArm', 'leftUpperArm'],
      ['mixamorig:LeftForeArm', 'leftLowerArm'],
      ['mixamorig:LeftUpLeg', 'leftUpperLeg'],
      ['mixamorig:LeftHandThumb1', 'leftThumbProximal'],
      ['mixamorig:RightHandPinky3', 'rightLittleDistal'],
      ['J_Bip_C_Hips', 'hips'],
      ['J_Bip_L_UpperArm', 'leftUpperArm'],
      ['J_Bip_R_LowerLeg', 'rightLowerLeg'],
      ['pelvis', 'hips'],
      ['spine_01', 'spine'],
      ['spine_02', 'chest'],
      ['spine_03', 'upperChest'],
      ['clavicle_l', 'leftShoulder'],
      ['upperarm_l', 'leftUpperArm'],
      ['lowerarm_r', 'rightLowerArm'],
      ['calf_l', 'leftLowerLeg'],
      ['ball_r', 'rightToes'],
      ['DEF-upper_arm.L', 'leftUpperArm'],
      ['DEF-forearm.R', 'rightLowerArm'],
      ['DEF-shin.L', 'leftLowerLeg'],
      ['ValveBiped.Bip01_L_UpperArm', 'leftUpperArm'],
      ['UpperChest', 'upperChest'],
    ];
    for (const [raw, expected] of cases) {
      assert.equal(matchHumanoidBone(raw), expected, `matchHumanoidBone("${raw}") (norm="${normalizeBoneName(raw)}")`);
    }
  });

  it('retargets Mixamo T-pose clip onto A-pose UE rig with missing intermediate spine, upright limbs (< 0.005 rad), and scaled hip height', () => {
    // Source: Mixamo T-pose rig (hip height 1.0 m, 3 spine bones Spine->Spine1->Spine2, horizontal arms along +X)
    const srcSkel = createSkeleton([
      { name: 'mixamorig:Hips', parent: -1, pos: [0, 1.0, 0] },
      { name: 'mixamorig:Spine', parent: 0, pos: [0, 0.15, 0] },
      { name: 'mixamorig:Spine1', parent: 1, pos: [0, 0.15, 0] },
      { name: 'mixamorig:Spine2', parent: 2, pos: [0, 0.15, 0] },
      { name: 'mixamorig:Neck', parent: 3, pos: [0, 0.15, 0] },
      { name: 'mixamorig:Head', parent: 4, pos: [0, 0.15, 0] },
      { name: 'mixamorig:LeftArm', parent: 3, pos: [0.2, 0.1, 0] },
      { name: 'mixamorig:LeftForeArm', parent: 6, pos: [0.3, 0, 0] },
      { name: 'mixamorig:LeftHand', parent: 7, pos: [0.28, 0, 0] },
      { name: 'mixamorig:LeftUpLeg', parent: 0, pos: [0.1, -0.05, 0] },
      { name: 'mixamorig:LeftLeg', parent: 9, pos: [0, -0.45, 0] },
      { name: 'mixamorig:LeftFoot', parent: 10, pos: [0, -0.50, 0] },
    ]);

    // Target: Taller UE A-pose rig (hip height 1.4 m, only 2 spine bones missing Spine2/upperChest,
    // left upper arm angled 45° DOWN in A-pose with a DIFFERENT local bone axis where +Y points along arm!)
    const aPoseArmRot = quatFromAxisAngle([0, 0, 1], -Math.PI * 0.75); // maps local +Y -> (cos45, -sin45, 0) (45° down A-pose!)
    const dstSkel = createSkeleton([
      { name: 'pelvis', parent: -1, pos: [0, 1.4, 0] },
      { name: 'spine_01', parent: 0, pos: [0, 0.25, 0] },
      { name: 'spine_02', parent: 1, pos: [0, 0.30, 0] }, // missing upperChest!
      { name: 'neck_01', parent: 2, pos: [0, 0.25, 0] },
      { name: 'head', parent: 3, pos: [0, 0.20, 0] },
      { name: 'upperarm_l', parent: 2, pos: [0.24, 0.20, 0], rot: aPoseArmRot },
      { name: 'lowerarm_l', parent: 5, pos: [0, 0.38, 0] }, // along local +Y (which is 45° down in bind!)
      { name: 'hand_l', parent: 6, pos: [0, 0.34, 0] },
      { name: 'thigh_l', parent: 0, pos: [0.14, -0.07, 0] },
      { name: 'calf_l', parent: 8, pos: [0, -0.65, 0] },
      { name: 'foot_l', parent: 9, pos: [0, -0.68, 0] },
    ]);

    const map = createRetargetMap(srcSkel, dstSkel);
    assert.ok(map.pairCount >= 10, `Expected >=10 auto-matched bones, got ${map.pairCount}`);
    assert.ok(Math.abs(map.hipScale - 1.4) < 0.02, `Expected hipScale ~1.4, got ${map.hipScale}`);

    // Build source clip:
    //  t=0.0: pure T-pose (arms horizontal +X, hips at 1.0)
    //  t=0.5: raise LeftArm +30° up, twist skipped Spine2 +25° around Y, jump hips +0.25 m up!
    const qId = [0, 0, 0, 1];
    const qArmUp30 = quatFromAxisAngle([0, 0, 1], 30 * Math.PI / 180);
    const qSpine2Twist = quatFromAxisAngle([0, 1, 0], 25 * Math.PI / 180);
    const srcClip = createAnimationClip('raise_and_jump', [
      { target: 'mixamorig:Hips', path: 'translation', times: [0, 0.5], values: [0, 1.0, 0, 0, 1.25, 0] },
      { target: 'mixamorig:Spine2', path: 'rotation', times: [0, 0.5], values: [...qId, ...qSpine2Twist] },
      { target: 'mixamorig:LeftArm', path: 'rotation', times: [0, 0.5], values: [...qId, ...qArmUp30] },
    ]);

    const dstClip = retargetClip(srcClip, map, { name: 'ue_raise_and_jump' });
    const dstMixer = createAnimationMixer(dstSkel);
    dstMixer.addClip(dstClip);
    dstMixer.play('ue_raise_and_jump', { loop: 'once' });

    // 1) Check t=0.0: A-pose target must raise arms into exact horizontal T-pose (+X)!
    dstMixer.update(0);
    const u0 = dstSkel.getJointWorldPosition('upperarm_l');
    const l0 = dstSkel.getJointWorldPosition('lowerarm_l');
    const armDir0 = vec3.normalize(vec3.sub(l0, u0));
    const angleErr0 = Math.acos(Math.max(-1, Math.min(1, vec3.dot(armDir0, [1, 0, 0]))));
    assert.ok(angleErr0 < 0.005, `T-pose <-> A-pose arm direction error ${angleErr0} rad must be < 0.005 rad (got [${armDir0}])`);

    // 2) Check t=0.5: target arm raises +30° above +X (rotated by +25° Y from skipped Spine2!) AND hips scale by 1.4x!
    dstMixer.update(0.5);
    const u1 = dstSkel.getJointWorldPosition('upperarm_l');
    const l1 = dstSkel.getJointWorldPosition('lowerarm_l');
    const armDir1 = vec3.normalize(vec3.sub(l1, u1));
    // Expected world arm dir on source at t=0.5: R_y(25°) * R_z(30°) * [1, 0, 0]
    const expectedLocal = quatRotateVec3(qArmUp30, [1, 0, 0]);
    const expectedWorld = vec3.normalize(quatRotateVec3(qSpine2Twist, expectedLocal));
    const angleErr1 = Math.acos(Math.max(-1, Math.min(1, vec3.dot(armDir1, expectedWorld))));
    assert.ok(angleErr1 < 0.005, `Animated arm direction error ${angleErr1} rad must be < 0.005 rad`);

    // Missing intermediate Spine2 (+25° Y twist) must carry cleanly into target neck_01 world rotation!
    const neckQuat = mat4ToQuat(dstSkel.worldMatrices, [0, 0, 0, 1], dstSkel.resolveJoint('neck_01') * 16, 0);
    const neckFwd = vec3.normalize(quatRotateVec3(neckQuat, [0, 0, 1]));
    const expectedNeckFwd = vec3.normalize(quatRotateVec3(qSpine2Twist, [0, 0, 1]));
    const neckErr = Math.acos(Math.max(-1, Math.min(1, vec3.dot(neckFwd, expectedNeckFwd))));
    assert.ok(neckErr < 0.005, `Missing intermediate Spine2 twist transfer error ${neckErr} rad must be < 0.005 rad`);

    // Hip-height root translation scaling: +0.25 m on 1.0 m rig -> +0.35 m on 1.4 m rig (1.4 + 0.35 = 1.75 m)
    const hipPos1 = dstSkel.getJointWorldPosition('pelvis');
    const expectedHipY = 1.4 + 0.25 * map.hipScale;
    assert.ok(Math.abs(hipPos1[1] - expectedHipY) < 0.005, `Expected scaled hip Y=${expectedHipY}, got ${hipPos1[1]}`);

    // 3) Live zero-alloc retargetPose produces identical result
    srcSkel.setJointPose('mixamorig:Hips', { pos: [0, 1.25, 0] });
    srcSkel.setJointPose('mixamorig:Spine2', { rot: qSpine2Twist });
    srcSkel.setJointPose('mixamorig:LeftArm', { rot: qArmUp30 });
    retargetPose(srcSkel, dstSkel, map);
    const liveU = dstSkel.getJointWorldPosition('upperarm_l');
    const liveL = dstSkel.getJointWorldPosition('lowerarm_l');
    const liveDir = vec3.normalize(vec3.sub(liveL, liveU));
    const liveErr = Math.acos(Math.max(-1, Math.min(1, vec3.dot(liveDir, expectedWorld))));
    assert.ok(liveErr < 0.005, `Live retargetPose error ${liveErr} rad must be < 0.005 rad`);
  });
});
