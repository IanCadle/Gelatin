// Wave 14A Integration Verification:
//   1. Live Rust Naga 31.0.1 validation + strict WebGPU 1.0 limits (<= 8 storage bufs, <= 16 sampled tex, <= 4 storage tex)
//      across PBR_MESH_WGSL, PBR_DIRECT_MESH_WGSL, MESHLET_RENDER_WGSL, VISBUF_RESOLVE*_WGSL (DDGI off & on) & PATHTRACE_PROBES_WGSL
//   2. Sector-quantized 256 m Float64 FloatingOrigin in WebGpuCinemaRenderer at 10,000,000 m (0.000 px TAA rebase, trueAltitudeY64, particleShiftDelta)
//   3. Lazy opt-in Huge Worlds v1.4 hooks on WebGpuCinemaRenderer (setGI('ddgi'), setVsm, setRvt, setPlanetAtmosphere) + 0-leak teardown
//   4. Viewer opt-in wiring (mountViewer options + handle methods, 0 unknown-option warnings)
//   5. Meshlet runtime Float64 RTE origin, lazy Hybrid SW Raster (24 px desktop / 8 px mobile TBDR), VisBuffer DDGI, & lazy OutOfCoreDagStreamer
//   6. Legacy Probe Path Tracer 3-bug fixes (scheduled probeIndices, relocated origins, shared SO(3) rayRotation)
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { canvas, devices, install, log, makeDevice, memory } from './helpers/fake-gpu.mjs';
import { geom, defineMaterial, mountViewer } from '../src/index.mjs';
import { FloatingOrigin64 } from '../src/world/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import { injectDdgiWgsl } from '../src/gpu/pbr-include.mjs';
import { PBR_MESH_WGSL, PBR_DIRECT_MESH_WGSL } from '../src/gpu/shaders-core.mjs';
import { buildCustomFieldPbrWgsl } from '../src/gpu/extra-shaders.mjs';
import { DDGI_SAMPLE_INCLUDE_WGSL, DDGI_TRACE_CASCADE_WGSL, CascadedDdgiSystem, buildSphericalFibRotation3x3 } from '../src/gpu/ddgi-cascade.mjs';
import { PLANET_ATMO_SAMPLE_INCLUDE_WGSL } from '../src/gpu/planet-atmo.mjs';
import { VSM_PAGE_RASTER_WGSL, buildPlanetSkyPassWgsl } from '../src/gpu/world-passes.mjs';
import { PATHTRACE_PROBES_WGSL, PT_MAX_PROBE_SLOTS, PT_PROBE_UNIFORM_BYTES, PT_PROBE_UNIFORM_STRIDE, BoundedPathTracer } from '../src/gpu/pathtrace.mjs';
import { DdgiProbeGrid, updateProbeGridCpu } from '../src/gpu/gi-probes.mjs';
import { buildMeshletHierarchy, attachMeshletRuntime, MESHLET_RENDER_WGSL } from '../src/meshlet/index.mjs';
import { SwVisRasterizer, CS_SW_RASTER_DEPTH_WGSL } from '../src/meshlet/sw-raster.mjs';
import { VISBUF_RESOLVE_WGSL, VISBUF_RESOLVE_DIRECT_WGSL, VISBUF_RESOLVE_DIRECT_SKY_WGSL, createVisBufferController } from '../src/meshlet/visbuffer.mjs';

install();
const warnings = [];
console.warn = (...a) => { warnings.push(a.join(' ')); };

// Live Rust Naga 31.0.1 WGSL validator when sibling checkout is present (100% CPU-only, zero GPU!)
const NAGA_LOADER_PATH = path.resolve(import.meta.dirname, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs');
let validateWgslSync = null;
if (fs.existsSync(NAGA_LOADER_PATH)) {
  const mod = await import(pathToFileURL(NAGA_LOADER_PATH).href);
  await mod.loadGlslBridge();
  validateWgslSync = mod.validateWgslSync;
}

function extractDdgiHelpers() {
  const s = DDGI_SAMPLE_INCLUDE_WGSL.indexOf('const DDGI_PI');
  const e = DDGI_SAMPLE_INCLUDE_WGSL.indexOf('@group(0) @binding(23)');
  assert.ok(s >= 0 && e > s, 'DDGI helper slice markers must exist');
  return DDGI_SAMPLE_INCLUDE_WGSL.slice(s, e);
}

function assertNagaAndWebGpu10(name, wgsl, { maxTotalStorageBufs = 8 } = {}) {
  assert.equal(/\batomic\s*<\s*[ui]64\s*>/.test(wgsl), false, `${name}: forbidden 64-bit atomic`);
  const storageBufs = (wgsl.match(/\bvar\s*<\s*storage\b/g) || []).length;
  const sampledTex = (wgsl.match(/\bvar\s+\w+\s*:\s*texture_(?!storage)/g) || []).length;
  const storageTex = (wgsl.match(/\bvar\s+\w+\s*:\s*texture_storage_/g) || []).length;
  assert.ok(storageBufs <= maxTotalStorageBufs, `${name}: storage buffers ${storageBufs} > ${maxTotalStorageBufs}`);
  assert.ok(sampledTex <= 16, `${name}: sampled textures ${sampledTex} > 16`);
  assert.ok(storageTex <= 4, `${name}: storage textures ${storageTex} > 4`);
  if (validateWgslSync) {
    const res = validateWgslSync(wgsl);
    assert.equal(res.ok, true, `${name} failed naga 31.0.1 validation: ${JSON.stringify(res.errors ?? res)}`);
  }
  return { storageBufs, sampledTex, storageTex };
}

const BOX = geom.bevelBox(1, 1, 1, 0.04, 1);
const BALL = geom.sphere(0.8, 24, 16);
const CAMERA = { eye: [0, 2, 10], target: [0, 0, 0] };

// ============================================================================
// 1. Live Naga 31.0.1 Validation + WebGPU 1.0 Limits (DDGI OFF & ON)
// ============================================================================

test('Naga 31.0.1 validates all wired PBR, Meshlet, VisBuffer (DDGI off/on) & Probe PathTracer shaders within WebGPU 1.0 limits', () => {
  const ddgiHelpers = extractDdgiHelpers();

  const pbrOff = assertNagaAndWebGpu10('PBR_MESH_WGSL (DDGI off)', PBR_MESH_WGSL);
  const pbrOn = assertNagaAndWebGpu10('PBR_MESH_WGSL (DDGI on)', injectDdgiWgsl(PBR_MESH_WGSL, ddgiHelpers));
  assert.ok(injectDdgiWgsl(PBR_MESH_WGSL, ddgiHelpers).includes('ddgiSampleTwoCascades'));
  assert.equal(pbrOff.storageBufs, pbrOn.storageBufs);
  assert.ok(pbrOn.sampledTex <= 16);

  assertNagaAndWebGpu10('PBR_DIRECT_MESH_WGSL (DDGI off)', PBR_DIRECT_MESH_WGSL);
  assertNagaAndWebGpu10('PBR_DIRECT_MESH_WGSL (DDGI on)', injectDdgiWgsl(PBR_DIRECT_MESH_WGSL, ddgiHelpers));

  // MESHLET_RENDER_WGSL declares 5 VERTEX-only storage bufs + 6 FRAGMENT-only storage bufs (<= 8 per stage in WebGPU 1.0!)
  const mOff = assertNagaAndWebGpu10('MESHLET_RENDER_WGSL (DDGI off)', MESHLET_RENDER_WGSL, { maxTotalStorageBufs: 11 });
  const mOn = assertNagaAndWebGpu10('MESHLET_RENDER_WGSL (DDGI on)', injectDdgiWgsl(MESHLET_RENDER_WGSL, ddgiHelpers), { maxTotalStorageBufs: 11 });
  assert.ok(mOff.sampledTex <= 16 && mOn.sampledTex <= 16);

  const visMrt = assertNagaAndWebGpu10('VISBUF_RESOLVE_WGSL (DDGI on)', injectDdgiWgsl(VISBUF_RESOLVE_WGSL, ddgiHelpers));
  assert.equal(visMrt.storageBufs, 8, 'VisBuffer Resolve must stay at exact 8/8 storage buffers');
  assert.equal(visMrt.sampledTex, 16, 'VisBuffer Resolve with DDGI must stay at exact 16/16 sampled textures');

  assertNagaAndWebGpu10('VISBUF_RESOLVE_DIRECT_WGSL (DDGI off)', VISBUF_RESOLVE_DIRECT_WGSL);
  assertNagaAndWebGpu10('VISBUF_RESOLVE_DIRECT_WGSL (DDGI on)', injectDdgiWgsl(VISBUF_RESOLVE_DIRECT_WGSL, ddgiHelpers));
  assertNagaAndWebGpu10('VISBUF_RESOLVE_DIRECT_SKY_WGSL (DDGI on)', injectDdgiWgsl(VISBUF_RESOLVE_DIRECT_SKY_WGSL, ddgiHelpers));

  const pt = assertNagaAndWebGpu10('PATHTRACE_PROBES_WGSL (3-bug parity)', PATHTRACE_PROBES_WGSL);
  assert.ok(pt.storageBufs <= 8);
});

// ============================================================================
// 2. Sector-Quantized 256 m FloatingOrigin64 at 10,000,000 m
// ============================================================================

test('WebGpuCinemaRenderer uses 256 m sector-quantized Float64 RTE with 0-thrash intra-sector motion & < 1e-4 px TAA rebase at 10,000 km', async () => {
  const FAR = 10_000_000;
  const OBJ_X = FAR + 0.25; // fractional 0.25 m impossible in Float32 at 10,000,000 m!
  const r = new WebGpuCinemaRenderer({ environment: 'studio', ssao: false, ssgi: false, shadows: false, msaa: 1 });
  await r.init(canvas());
  await r.setScene({ objects: [{ id: 'farTower', mesh: BOX, transform: { pos: [OBJ_X, 0, 0] } }] });
  const rec = r._world.records.find('farTower');
  assert.equal(rec.pos64[0], OBJ_X);

  // Frame 0 near origin: RTE stays disabled at [0,0,0]
  r.render({ eye: [0, 3, 10], target: [0, 0, 0] }, 0, { force: true });
  assert.deepEqual([...r.getFloatingOrigin().rteOrigin64], [0, 0, 0]);
  assert.equal(r.getFloatingOrigin().epoch, 0);

  // Frame 1 at 10,000 km: snaps to floor(10,000,000 / 256) * 256 = 9,999,872
  const sec0 = Math.floor(FAR / 256) * 256;
  assert.equal(sec0, 9_999_872);
  r.render({ eye: [FAR, 8849, 10], target: [OBJ_X, 8849, 0] }, 0.016, { force: true });
  assert.equal(r.getFloatingOrigin().rteOrigin64[0], sec0);
  assert.equal(r.getFloatingOrigin().trueAltitudeY64, 8849);
  assert.equal(r._trueAltitudeY64, 8849);
  const gpuTx0 = r._world.instances.f32[rec.slot * 16 + 3];
  assert.ok(Math.abs(gpuTx0 - (OBJ_X - sec0)) < 1e-5, `expected exact 128.25, got ${gpuTx0}`);
  const epochAfterSnap = r.getFloatingOrigin().epoch;

  // Frame 2 moves +40 m INSIDE the same 256 m sector -> ZERO origin rebase & ZERO instance flush!
  let setOriginCalls = 0;
  const origSetRte = r._world.setRteOrigin.bind(r._world);
  r._world.setRteOrigin = (...args) => { setOriginCalls++; return origSetRte(...args); };

  const eyeA = [FAR + 40, 8849, 10];
  const tgtA = [OBJ_X, 8849, 0];
  r.render({ eye: eyeA, target: tgtA }, 0.032, { force: true });
  assert.equal(setOriginCalls, 0, 'moving inside a 256 m sector must NOT re-flush static instances');
  assert.equal(r.getFloatingOrigin().epoch, epochAfterSnap);
  assert.deepEqual([...r._particleShiftDelta], [0, 0, 0, 0]);

  // Capture pixel projection of OBJ in frame 2 (sector sec0)
  const vpPrev = r._steadyViewProj.slice();
  const projectPx = (vp, rx, ry, rz) => {
    const cx = vp[0] * rx + vp[4] * ry + vp[8] * rz + vp[12];
    const cy = vp[1] * rx + vp[5] * ry + vp[9] * rz + vp[13];
    const cw = vp[3] * rx + vp[7] * ry + vp[11] * rz + vp[15];
    return [((cx / cw) * 0.5 + 0.5) * 1920, (0.5 - (cy / cw) * 0.5) * 1080];
  };
  const [pxPrevX, pxPrevY] = projectPx(vpPrev, OBJ_X - sec0, -r.getFloatingOrigin().rteOrigin64[1], 0);

  // Frame 3 crosses into the NEXT 256 m sector (FAR + 140 > 10,000,128 -> sector = 10,000,128 = sec0 + 256)
  r.render({ eye: [FAR + 140, 400_000, 10], target: [OBJ_X, 400_000, 0] }, 0.048, { force: true });
  const sec1 = sec0 + 256;
  assert.equal(setOriginCalls, 1, 'crossing a 256 m sector boundary must trigger exactly 1 rebase');
  assert.equal(r.getFloatingOrigin().rteOrigin64[0], sec1);
  assert.equal(r.getFloatingOrigin().epoch, epochAfterSnap + 1);
  assert.equal(r._particleShiftDelta[0], -256);
  assert.equal(r._trueAltitudeY64, 400_000, 'LEO 400 km altitude preserved in Float64');

  // Verify rebased prevViewProj projects OBJ in the NEW sector to the EXACT same pixel as frame 2 (< 1e-4 px)!
  const newYOrigin = r.getFloatingOrigin().rteOrigin64[1];
  const [pxRebasedX, pxRebasedY] = projectPx(r.getPrevViewProj(), OBJ_X - sec1, -newYOrigin, 0);
  // Note: Y also jumped from 8849 -> 400000 so test a pure X sector jump separately for exact 0.000 px check:
  r.render({ eye: [FAR + 40, 10, 10], target: [OBJ_X, 0, 0] }, 0.064, { force: true });
  const secBefore = r.getFloatingOrigin().rteOrigin64.slice();
  const vpBefore = r._steadyViewProj.slice();
  const [p0x, p0y] = projectPx(vpBefore, OBJ_X - secBefore[0], 0 - secBefore[1], 0 - secBefore[2]);
  r.render({ eye: [FAR + 140, 10, 10], target: [OBJ_X, 0, 0] }, 0.080, { force: true });
  const secAfter = r.getFloatingOrigin().rteOrigin64.slice();
  assert.equal(secAfter[0] - secBefore[0], 256);
  const [p1x, p1y] = projectPx(r.getPrevViewProj(), OBJ_X - secAfter[0], 0 - secAfter[1], 0 - secAfter[2]);
  assert.ok(Math.abs(p1x - p0x) < 1e-4 && Math.abs(p1y - p0y) < 1e-4, `TAA reprojection jump must be < 1e-4 px, got dx=${Math.abs(p1x - p0x)}, dy=${Math.abs(p1y - p0y)}`);
  assert.ok(Number.isFinite(pxPrevX) && Number.isFinite(pxPrevY) && Number.isFinite(pxRebasedX) && Number.isFinite(pxRebasedY));

  r.dispose();
  assert.equal(memory(devices.at(-1)).bytes, 0);
});

test('WebGpuCinemaRenderer honors an explicit FloatingOrigin64 instance via opts.floatingOrigin', async () => {
  const fo = new FloatingOrigin64({ sectorSize: 512 });
  const r = new WebGpuCinemaRenderer({ environment: 'studio', floatingOrigin: fo, ssao: false, ssgi: false, shadows: false, msaa: 1 });
  await r.init(canvas());
  await r.setScene({ objects: [{ id: 'b', mesh: BOX, transform: { pos: [2048, 0, 0] } }] });
  assert.equal(r.getFloatingOrigin(), fo);
  r.render({ eye: [2100, 0, 5], target: [2048, 0, 0] }, 0, { force: true });
  assert.equal(fo.rteOrigin64[0], 2048);
  assert.equal(r._world.rteOrigin[0], 2048);
  r.dispose();
  assert.equal(memory(devices.at(-1)).bytes, 0);
});

// ============================================================================
// 3. Lazy Opt-In Huge Worlds v1.4 Subsystems on WebGpuCinemaRenderer
// ============================================================================

test('Huge Worlds v1.4 subsystems (DDGI, VSM, RVT, PlanetAtmo) are zero-alloc when disabled and cleanly activate, render & dispose on demand', async () => {
  log.errors.length = 0;
  const r = new WebGpuCinemaRenderer({ environment: 'day', ssao: false, ssgi: false, shadows: false, msaa: 1 });
  await r.init(canvas());
  await r.setScene({ objects: [{ id: 'box', mesh: BOX, material: { color: '#9ab' } }] });

  // Zero-alloc default state
  assert.equal(r._worldPasses, null, 'HugeWorldPasses must stay unallocated until opted in');
  assert.equal(r.ddgiEnabled, false);
  assert.equal(r.getDdgiWgsl(), '');
  assert.deepEqual(r.getWorldSubsystems(), {
    ddgi: null, vsm: null, rvt: null, planetAtmo: null,
    ddgiActive: false, vsmActive: false, rvtActive: false, planetAtmoActive: false,
  });

  // Turning off while never enabled must remain a zero-alloc no-op
  assert.equal(await r.setGI('off'), null);
  assert.equal(await r.setVsm(false), null);
  assert.equal(await r.setRvt(false), null);
  assert.equal(await r.setPlanetAtmosphere(false), null);
  assert.equal(r._worldPasses, null);

  // 1) Cascaded DDGI
  const ddgi = await r.setGI('ddgi');
  assert.ok(ddgi, 'setGI("ddgi") returns CascadedDdgiSystem');
  assert.equal(r.ddgiEnabled, true);
  assert.ok(r.getDdgiWgsl().includes('ddgiSampleTwoCascades'), 'DDGI WGSL helpers injected into Pipelines');
  assert.equal(r.getWorldSubsystems().ddgiActive, true);
  // Check @binding(23, 24, 25) bound to live DDGI textures & uniform buffer
  const mainEntries = r.getMainSceneBindGroup().entries;
  assert.equal(mainEntries.find((e) => e.binding === 23)?.resource, ddgi.ddgiIrrView);
  assert.equal(mainEntries.find((e) => e.binding === 24)?.resource, ddgi.ddgiDistView);
  assert.equal(mainEntries.find((e) => e.binding === 25)?.resource?.buffer, ddgi.cascadeUniformBuf);

  // 2) Virtual Shadow Maps
  const vsm = await r.setVsm(true);
  assert.ok(vsm, 'setVsm(true) returns VirtualShadowMapSystem');
  assert.equal(r.getWorldSubsystems().vsmActive, true);
  assert.ok(r._depthRequests >= 1, 'VSM requests resolved depth');

  // 3) Runtime Virtual Texturing
  const rvt = await r.setRvt(true);
  assert.ok(rvt, 'setRvt(true) returns RuntimeVirtualTextureSystem');
  assert.equal(r.getWorldSubsystems().rvtActive, true);

  // 4) Planetary Atmosphere
  const atmo = await r.setPlanetAtmosphere(true);
  assert.ok(atmo, 'setPlanetAtmosphere(true) returns PlanetaryAtmosphereSystem');
  assert.equal(r.getWorldSubsystems().planetAtmoActive, true);

  // Render at sea level and at 400 km orbital altitude with ALL 4 v1.4 subsystems active!
  assert.equal(r.render({ eye: [0, 10, 12], target: [0, 0, 0] }, 0.016, { force: true }), true);
  assert.equal(r.render({ eye: [0, 400_000, 12], target: [0, 400_000, 0] }, 0.032, { force: true }), true);
  assert.equal(log.errors.length, 0, `unexpected mock GPU errors: ${log.errors.join('; ')}`);

  // Disable each cleanly
  await r.setGI('off');
  assert.equal(r.ddgiEnabled, false);
  await r.setVsm(false);
  await r.setRvt(false);
  await r.setPlanetAtmosphere(false);
  assert.equal(r._depthRequests, 0, 'depth resolve request released after VSM+RVT disable');

  r.dispose();
  assert.equal(memory(devices.at(-1)).bytes, 0, 'zero leaked GPU bytes after Huge Worlds v1.4 teardown');
});

// ============================================================================
// 4. Viewer Opt-In Wiring (mountViewer options + handle methods)
// ============================================================================

test('mountViewer wires shadows:"vsm", gi:"ddgi", rvt, atmosphere:"planet", swRaster without warnings and exposes handle methods', async () => {
  warnings.length = 0;
  log.errors.length = 0;
  const host = canvas();
  const viewer = await mountViewer(host, { objects: [{ id: 'ball', mesh: BOX, material: { color: '#8ac' } }] }, {
    preferredBackend: 'webgpu',
    shadows: 'vsm',
    gi: 'ddgi',
    rvt: true,
    atmosphere: 'planet',
    swRaster: 'auto',
    ssao: false,
    ssgi: false,
    msaa: 1,
  });
  // Flush async init options
  await new Promise((r) => setTimeout(r, 40));

  const unknownOptWarns = warnings.filter((w) => /unknown/i.test(w) && /(gi|rvt|atmosphere|swRaster|shadows)/i.test(w));
  assert.equal(unknownOptWarns.length, 0, `unexpected unknown-option warnings: ${unknownOptWarns.join('; ')}`);

  assert.ok(viewer.getFloatingOrigin(), 'viewer.getFloatingOrigin() exposed');
  const sub = viewer.getWorldSubsystems();
  assert.equal(sub.ddgiActive, true);
  assert.equal(sub.vsmActive, true);
  assert.equal(sub.rvtActive, true);
  assert.equal(sub.planetAtmoActive, true);

  await viewer.advance(1 / 60);
  await viewer.setShadows(false);
  assert.equal(viewer.getWorldSubsystems().vsmActive, false);
  await viewer.setShadows('vsm');
  assert.equal(viewer.getWorldSubsystems().vsmActive, true);
  await viewer.setGI('off');
  assert.equal(viewer.getWorldSubsystems().ddgiActive, false);
  await viewer.setRvt(false);
  await viewer.setPlanetAtmosphere(false);

  viewer.dispose();
  assert.equal(memory(devices.at(-1)).bytes, 0, 'zero leaked GPU bytes after viewer dispose');
});

// ============================================================================
// 5. Meshlet Runtime: Float64 RTE, Lazy SW Raster (24 px / 8 px), VisBuffer DDGI, Lazy OutOfCoreDagStreamer
// ============================================================================

test('attachMeshletRuntime supports Float64 pos64 RTE shifting, lazy swRaster (24 px desktop vs 8 px mobile), VisBuffer DDGI, and lazy dagStreamer', async () => {
  log.errors.length = 0;
  const asset = buildMeshletHierarchy(BALL, { maxLodLevels: 3 });

  // A) Desktop WebGPU renderer with Float64 RTE + VisBuffer + swRaster:'auto' + dagStreamer:true
  const r = new WebGpuCinemaRenderer({ environment: 'studio', ssao: false, ssgi: false, shadows: false, msaa: 1 });
  await r.init(canvas());
  await r.setScene({ objects: [] });

  const FAR_X = 10_000_000.25;
  const rt = attachMeshletRuntime(r, asset, {
    id: 'huge_meshlets',
    instances: [{ id: 'far_inst', pos: [FAR_X, 0, 0] }],
    visBuffer: true,
    swRaster: 'auto',
    dagStreamer: { slabBytes: 1024 * 1024, maxPages: 128 },
  });
  await rt.whenTexturesReady();

  assert.equal(rt.getState().visBufferActive, true);
  assert.equal(rt.getState().swRasterActive, true);
  assert.equal(rt.getState().swPixelThresholdPx, 24, 'Desktop auto swRaster resolves to 24 px');
  assert.equal(rt.getState().dagStreamerActive, true);
  assert.ok(rt.getDagStreamer(), 'lazy OutOfCoreDagStreamer instantiated');
  assert.equal(rt.visBufferProvider.maxSampledTexturesPerStage, 14, '14 sampled textures when DDGI off');

  // Enable DDGI -> VisBuffer switches cleanly to 16/16 sampled textures
  await r.setGI('ddgi');
  assert.equal(rt.visBufferProvider.maxSampledTexturesPerStage, 16, '16 sampled textures when DDGI on');

  // Render at 10,000,000 m -> meshlet runtime receives ctx.rteOrigin64 and uploads exact 128.25 in Float32!
  const sec0 = Math.floor(FAR_X / 256) * 256;
  assert.equal(r.render({ eye: [FAR_X, 2, 10], target: [FAR_X, 0, 0] }, 0.016, { force: true }), true);
  assert.equal(rt.rteOrigin64[0], sec0);
  assert.ok(rt.getDagStreamer().tick >= 1, 'dagStreamer.beginFrame() called during render');

  // Verify exact Float64 -> Float32 shifted translation inside GPU instance buffer
  const dev = devices.at(-1);
  const instBuf = [...dev.live].find((x) => x.kind === 'buffer' && x.size === 96 && new Float32Array(x.mem.buffer)[3] === FAR_X - sec0);
  assert.ok(instBuf, `expected exact shifted Float32 translation ${FAR_X - sec0} in meshlet instance buffer`);
  assert.equal(log.errors.length, 0, `unexpected mock GPU errors: ${log.errors.join('; ')}`);

  // B) Mobile TBDR swRaster:'auto' resolves to 8 px threshold
  const mobileMockRenderer = {
    capabilities: () => ({ isMobileTbdr: true, isTbdr: true }),
    getMainSceneBindGroupLayout: () => r.getMainSceneBindGroupLayout(),
    getFrameGraphTargets: () => r.getFrameGraphTargets(),
    getFrameBuffer: () => r.getFrameBuffer(),
    ddgiEnabled: false,
    getDdgiWgsl: () => '',
  };
  const mobVis = createVisBufferController({
    id: 'mob_sw',
    device: r.device,
    queue: r.device.queue,
    renderer: mobileMockRenderer,
    swRaster: 'auto',
    getResources: () => ({}),
    getMaterialBins: () => [0],
    getDrawParams: () => ({ vizMode: 0, useOwnMat: false, hasOwnTex: false }),
  });
  await mobVis.whenSwReady();
  assert.equal(mobVis.swRasterActive, true);
  assert.equal(mobVis.swPixelThresholdPx, 8, 'Mobile TBDR auto swRaster resolves to 8 px');
  mobVis.destroy();

  rt.dispose();
  r.dispose();
  assert.equal(memory(devices.at(-1)).bytes, 0, 'zero leaked GPU bytes after meshlet + swRaster + dagStreamer dispose');
});

// ============================================================================
// 6. Legacy Probe Path Tracer 3-Bug Fixes (Scheduled List, Relocated Origins, SO(3) Rotation)
// ============================================================================

test('BoundedPathTracer.bakeProbes() packs scheduled probeIndices, relocated origins & SO(3) rayRotation (PT_PROBE_UNIFORM_BYTES === 1408)', () => {
  assert.equal(PT_PROBE_UNIFORM_BYTES, 1408);
  const mockDev = makeDevice();
  const mockEnc = mockDev.createCommandEncoder();
  const mkBuf = () => mockDev.createBuffer({ size: 64, usage: GPUBufferUsage.STORAGE });

  const pt = new BoundedPathTracer(mockDev);
  pt.packedScene = {
    gpu: {
      vertexBuffer: mkBuf(),
      indexBuffer: mkBuf(),
      materialBuffer: mkBuf(),
      blasNodesBuffer: mkBuf(),
      blasTriIndicesBuffer: mkBuf(),
      tlasNodesBuffer: mkBuf(),
      instancesBuffer: mkBuf(),
    },
  };
  const ddgiGrid = new DdgiProbeGrid(null, { counts: [4, 2, 4], min: [0, 0, 0], max: [6, 2, 6] });
  ddgiGrid.probeStates.set([0.25, -0.15, 0.4, 0], 5 * 4);
  ddgiGrid.probeStates.set([-0.3, 0.2, -0.1, 0], 12 * 4);
  const outRayBuf = mockDev.createBuffer({ size: 64 * 32 * 16, usage: GPUBufferUsage.STORAGE });

  const rot = buildSphericalFibRotation3x3(7);
  const res = pt.bakeProbes(mockEnc, ddgiGrid, outRayBuf, {
    probeIndices: [5, 12],
    rayRotation: rot,
    raysPerProbe: 32,
  });
  assert.equal(res.tracedRays, 64);
  assert.equal(res.usedScheduledList, true);
  assert.equal(res.usedRelocation, true);
  assert.equal(res.rayRotation, rot);

  assert.equal(pt.probeUniformBuf.size, PT_MAX_PROBE_SLOTS * PT_PROBE_UNIFORM_STRIDE);
  const u32 = new Uint32Array(pt.probeUniformBuf.mem.buffer);
  const f32 = new Float32Array(pt.probeUniformBuf.mem.buffer);
  assert.equal(u32[16], 1, 'useScheduledList flag set');
  assert.equal(u32[17], 1, 'useRelocation flag set');
  assert.ok(Math.abs(f32[20] - rot.row0[0]) < 1e-6);
  assert.ok(Math.abs(f32[24] - rot.row1[0]) < 1e-6);
  assert.ok(Math.abs(f32[28] - rot.row2[0]) < 1e-6);
  assert.equal(u32[32], 5, 'scheduled probe slot 0 must be probe index 5');
  assert.equal(u32[33], 12, 'scheduled probe slot 1 must be probe index 12');
  assert.ok(Math.abs(f32[96] - 0.25) < 1e-6, 'relocated offset X for scheduled probe 0 (idx 5)');
  assert.ok(Math.abs(f32[97] - (-0.15)) < 1e-6, 'relocated offset Y for scheduled probe 0 (idx 5)');
  assert.ok(Math.abs(f32[100] - (-0.3)) < 1e-6, 'relocated offset X for scheduled probe 1 (idx 12)');
  pt.destroy();
});

test('updateProbeGridCpu() respects opts.rayRotation with identity parity', () => {
  const mkGrid = () => new DdgiProbeGrid(null, { counts: [2, 2, 2], min: [-1, 0, -1], max: [1, 2, 1] });
  const traceRay = (_origin, dir) => {
    const dot = Math.max(0, dir[0] * 0.8 + dir[1] * 0.5 + dir[2] * 0.3);
    return { radiance: [dot * 4, dot * 2, 0.2], distance: 10, backface: false };
  };
  const gA = mkGrid();
  const gB = mkGrid();
  const gRot = mkGrid();
  const identity = { row0: [1, 0, 0], row1: [0, 1, 0], row2: [0, 0, 1] };
  updateProbeGridCpu(gA, traceRay, { raysPerProbe: 8, hysteresis: 0 });
  updateProbeGridCpu(gB, traceRay, { raysPerProbe: 8, hysteresis: 0, rayRotation: identity });
  updateProbeGridCpu(gRot, traceRay, { raysPerProbe: 8, hysteresis: 0, rayRotation: buildSphericalFibRotation3x3(11) });

  for (let i = 0; i < gA.irradianceData.length; i++) {
    assert.ok(Math.abs(gA.irradianceData[i] - gB.irradianceData[i]) < 1e-6, 'identity rayRotation must match default');
  }
  let maxDiff = 0;
  for (let i = 0; i < gA.irradianceData.length; i++) maxDiff = Math.max(maxDiff, Math.abs(gA.irradianceData[i] - gRot.irradianceData[i]));
  assert.ok(maxDiff > 1e-4, `rotated Fibonacci sphere must sample distinct directions (maxDiff=${maxDiff})`);
});

// ============================================================================
// 7. Wave 14C Live-Render Root Wires: Naga 31.0.1 + Dawn WebGPU 1.0 Legality
// ============================================================================

test('Naga 31.0.1 validates Wave 14C displaced FieldGraph PBR, VSM sub-page raster, DDGI trace, Orbital Planet Sky & Dawn-uniform SW raster passes', () => {
  assertNagaAndWebGpu10('VSM_PAGE_RASTER_WGSL (sub-page zoom)', VSM_PAGE_RASTER_WGSL);
  assertNagaAndWebGpu10('PLANET_SKY_PASS_WGSL (direct + HDR)', buildPlanetSkyPassWgsl(PLANET_ATMO_SAMPLE_INCLUDE_WGSL));
  assertNagaAndWebGpu10('DDGI_TRACE_CASCADE_WGSL (CWBVH shadow fallback)', DDGI_TRACE_CASCADE_WGSL);
  assertNagaAndWebGpu10('CS_SW_RASTER_DEPTH_WGSL (Dawn uniform barriers)', CS_SW_RASTER_DEPTH_WGSL);
  // Dawn/Tint rejects early `return` on non-uniform `var<workgroup>` before any `workgroupBarrier()`.
  const swBodyStart = CS_SW_RASTER_DEPTH_WGSL.indexOf('fn cs_sw_raster_depth');
  const lastBarrier = CS_SW_RASTER_DEPTH_WGSL.lastIndexOf('workgroupBarrier()');
  assert.ok(swBodyStart >= 0 && lastBarrier > swBodyStart);
  assert.equal(/\breturn\b/.test(CS_SW_RASTER_DEPTH_WGSL.slice(swBodyStart, lastBarrier)), false,
    'CS_SW_RASTER_DEPTH_WGSL must not return before its final workgroupBarrier() (Dawn/Tint uniformity)');

  const dispMat = defineMaterial(({ pos, normal, time, Var, If, Loop, sin, cos, color, uniform }) => {
    const amp = uniform('amp', 0.25);
    const h = Var(0);
    Loop(3, ({ i, Break, Continue }) => {
      If(i.eq(1), () => Continue());
      If(i.gt(2), () => Break());
      h.addAssign(sin(pos.x.mul(i.toFloat().add(2)).add(time)).mul(amp));
    });
    const col = Var(color('#2d6cdf'));
    If(h.gt(0.01), () => col.assign(color('#f29938'))).Else(() => col.assign(color('#214b8f')));
    return {
      positionOffset: normal.mul(h).add(cos(pos.z.mul(4)).mul(0.03)),
      maxDisplacement: 0.4,
      displacementSpace: 'local',
      color: col,
      roughness: 0.35,
    };
  }, { id: 'naga_v14c_disp' });

  const fg = dispMat.fieldGraph;
  assert.equal(fg.vertexCompiled?.hasVertexStage, true);
  const wgslLocal = buildCustomFieldPbrWgsl(fg.wgsl, 'mesh', {
    displacementSpace: 'local',
  });
  assert.ok(wgslLocal.includes('g4_eval_vertex('), 'displaced shader must invoke g4_eval_vertex in vertex stage');
  assertNagaAndWebGpu10('FieldGraph Displaced PBR (local)', wgslLocal);

  const wgslWorld = buildCustomFieldPbrWgsl(fg.wgsl, 'mesh', {
    displacementSpace: 'world',
  });
  assertNagaAndWebGpu10('FieldGraph Displaced PBR (world)', wgslWorld);
});

test('SwVisRasterizer uses dedicated non-storage indirectArgsBuf (Dawn WebGPU 1.0 legal) and CascadedDdgiSystem.encodeTracePass cleans up fallback VSM', () => {
  const dev = makeDevice();
  const sw = new SwVisRasterizer(dev, { width: 320, height: 180, maxVisibleClusters: 64 });
  assert.ok(sw.indirectArgsBuf, 'dedicated indirectArgsBuf must be created');
  assert.equal((sw.indirectArgsBuf.usage & GPUBufferUsage.STORAGE), 0, 'indirectArgsBuf must NOT have STORAGE usage');
  assert.notEqual((sw.indirectArgsBuf.usage & GPUBufferUsage.INDIRECT), 0, 'indirectArgsBuf must have INDIRECT usage');

  const enc = dev.createCommandEncoder();
  const mkStorage = (size = 256) => dev.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  const drawInd = dev.createBuffer({ size: 32, usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  const srcVis = mkStorage(64 * 8);
  const dstVis = mkStorage(64 * 8);
  const mBuf = mkStorage(512);
  const iBuf = mkStorage(512);
  const splitOut = sw.encodeSplitPass(enc, {
    frameBuffer: dev.createBuffer({ size: 1280, usage: GPUBufferUsage.UNIFORM }),
    geomSlabBuffer: mBuf,
    dynSlabBuffer: iBuf,
    srcVisListBuffer: srcVis,
    srcDrawIndirectBuffer: drawInd,
    width: 320,
    height: 180,
    maxVisClusters: 64,
    pixelThresholdPx: 24,
  });
  assert.ok(splitOut?.visListBuffer && splitOut?.hwDrawIndirectBuffer, 'encodeSplitPass returns split list & patched HW drawIndirect');
  sw.dispose();

  const ddgi = new CascadedDdgiSystem(dev, { nearBudget: 8, farBudget: 0 });
  ddgi.updateOrigin64([0, 2, 0], [0, 0, 0], { tlasInstanceCount: 1 });
  const fakeCwbvh = {
    vertexBuffer: mkStorage(256),
    indexBuffer: mkStorage(256),
    materialBuffer: mkStorage(256),
    blasNodesBuffer: mkStorage(256),
    blasTriIndicesBuffer: mkStorage(256),
    tlasNodesBuffer: mkStorage(256),
    instancesBuffer: mkStorage(256),
  };
  assert.equal(ddgi.encodeTracePass(enc, fakeCwbvh, null), true);
  assert.ok(ddgi._dummyVsmBuf, 'fallback VSM uniform buffer allocated when VSM is off');
  ddgi.dispose();
  assert.equal(ddgi._dummyVsmBuf, null, 'fallback VSM resources freed on dispose');
});
