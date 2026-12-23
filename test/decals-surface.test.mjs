// Clustered surface decals evaluated before PBR lighting:
// Surface decals evaluate BEFORE PBR lighting across every surface route (ordinary, skinned,
// scatter, defineMaterial, culled large scenes, streaming terrain biome & PBR/field, forward
// & VisBuffer meshlets), using 0 extra sampled textures (existing MaterialTextures atlas),
// one <=16 KB uniform block at @group(3) @binding(11), cluster lists placed after the 2 MiB
// reserved sun-tile region in _clusterBuffer (running even with 0 lamps!), honouring every
// option on both scene.addDecal() and setDecals(), and warning cleanly on WebGL 2 / Software.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { canvas, devices, install, log, memory } from './helpers/fake-gpu.mjs';
import { createScene, geom, defineMaterial, packCompactScatter } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import {
  DecalManager,
  packDecals,
  DECAL_STRIDE_FLOATS,
  DECAL_OVERLAY_WGSL,
  DECAL_APPLY_WGSL,
} from '../src/gpu/ltc-decals.mjs';
import * as shadersCore from '../src/gpu/shaders-core.mjs';
import * as extraShaders from '../src/gpu/extra-shaders.mjs';
import { CDLOD_TERRAIN_WGSL, CDLOD_TERRAIN_PBR_WGSL, CdlodTerrainGpuPass, buildCdlodTerrainFieldWgsl } from '../src/gpu/terrain-cdlod.mjs';
import { MESHLET_RENDER_WGSL, buildMeshletHierarchy, attachMeshletRuntime } from '../src/meshlet/index.mjs';
import { VISBUF_RESOLVE_WGSL, VISBUF_RESOLVE_DIRECT_WGSL, VISBUF_RESOLVE_DIRECT_SKY_WGSL } from '../src/meshlet/visbuffer.mjs';
import { injectLightExtWgsl } from '../src/gpu/light-cookies.mjs';
import { injectSsssDiffWgsl } from '../src/gpu/ssss.mjs';
import { injectSunVisWgsl } from '../src/gpu/strands.mjs';
import { PBR_MESH_CULLED_WGSL } from '../src/gpu/cull-instances.mjs';
import { supports, collectOmittedFeatures, warnScene } from '../src/viewer/fallback.mjs';
import { mountViewer } from '../src/viewer/index.mjs';

install();

const CAMERA = { eye: [0, 3, 7], target: [0, 0.5, 0] };

function makeSolidTex(w, h, r, g, b, a = 255) {
  const rgba = new Uint8Array(w * h * 4);
  for (let i = 0; i < rgba.length; i += 4) {
    rgba[i] = r; rgba[i + 1] = g; rgba[i + 2] = b; rgba[i + 3] = a;
  }
  return { rgba, width: w, height: h };
}

function f32Diff(a, b) {
  if (a.length !== b.length) return true;
  for (let i = 0; i < a.length; i++) {
    if (Number.isNaN(a[i]) !== Number.isNaN(b[i]) || Math.abs(a[i] - b[i]) > 1e-6) return true;
  }
  return false;
}

test('7.2a: scene.addDecal() and setDecals() honour every option, parse string colors without NaN, respect size/scale/visible/layerMask/fadeAngle, and retain all 4 texture slots', async () => {
  const sc = createScene({ preset: 'studio', bloomStrength: 0, vignette: 0 });
  const albTex = makeSolidTex(8, 8, 220, 40, 40, 255);
  const nrmTex = makeSolidTex(8, 8, 128, 200, 255, 255);
  const mrTex = makeSolidTex(8, 8, 255, 64, 200, 255);
  const emTex = makeSolidTex(8, 8, 255, 180, 20, 255);

  const entry = sc.addDecal({
    id: 'full_decal',
    pos: [0, 0.2, 0],
    size: [2, 1, 2],
    scale: [2, 1, 3],
    color: '#0f0',
    opacity: 0.85,
    roughness: 0.25,
    metallic: 0.75,
    normalStrength: 1.6,
    emissive: '#ff8800',
    fadeAngle: 42,
    layerMask: 4,
    visible: true,
    baseColorTexture: albTex,
    normalTexture: nrmTex,
    metallicRoughnessTexture: mrTex,
    emissiveTexture: emTex,
  });

  // scene.addDecal must NOT drop metallicRoughnessTexture or emissiveTexture, and must honour fadeAngle alias
  assert.equal(entry.baseColorTexture, albTex, 'addDecal retains baseColorTexture');
  assert.equal(entry.normalTexture, nrmTex, 'addDecal retains normalTexture');
  assert.equal(entry.metallicRoughnessTexture, mrTex, 'addDecal retains metallicRoughnessTexture');
  assert.equal(entry.emissiveTexture, emTex, 'addDecal retains emissiveTexture');
  assert.equal(entry.fadeAngleDeg, 42, 'addDecal honours fadeAngle alias');
  assert.equal(entry.layerMask, 4, 'addDecal honours layerMask');
  assert.equal(entry.visible, true, 'addDecal honours visible');

  // Changing EVERY option must change packed GPU data, and visible:false must skip packing!
  const baseDesc = {
    id: 'd',
    pos: [0, 0.2, 0],
    halfExtents: [1, 0.5, 1],
    scale: [1, 1, 1],
    color: [0.5, 0.5, 0.5],
    opacity: 1,
    roughness: 0.5,
    metallic: 0.1,
    normalStrength: 1.0,
    emissive: [0, 0, 0],
    fadeAngleDeg: 75,
    layerMask: 1,
    visible: true,
  };
  const basePacked = packDecals([baseDesc]);
  const baseU32 = new Uint32Array(basePacked.buffer);
  const diffBuf = (other) => {
    const o = packDecals([other]);
    const oU32 = new Uint32Array(o.buffer);
    if (o.count !== basePacked.count || oU32.length !== baseU32.length) return true;
    for (let i = 0; i < baseU32.length; i++) if (baseU32[i] !== oU32[i]) return true;
    return false;
  };
  for (const [label, patch] of [
    ['roughness', { roughness: 0.9 }],
    ['metallic', { metallic: 0.9 }],
    ['normalStrength', { normalStrength: 2.2 }],
    ['emissive', { emissive: '#ff4400' }],
    ['scale', { scale: [3, 1, 2] }],
    ['fadeAngle', { fadeAngle: 30 }],
    ['layerMask', { layerMask: 8 }],
    ['visible:false', { visible: false }],
  ]) {
    assert.equal(diffBuf({ ...baseDesc, ...patch }), true, `changing ${label} must change packed decal GPU data`);
  }
  assert.equal(packDecals([{ ...baseDesc, visible: false }]).count, 0, 'visible:false decal must be excluded from packed count');

  // setDecals([{ color: '#0f0', size: [4, 1, 4] }]) must parse green (NO NaN!) and honour size [4, 1, 4]
  const dm = new DecalManager();
  dm.addDecal({ color: '#0f0', size: [4, 1, 4] });
  const gp = dm.pack();
  assert.equal(gp.count, 1);
  assert.equal(Number.isFinite(gp.f32[12]) && Number.isFinite(gp.f32[13]) && Number.isFinite(gp.f32[14]), true, 'string color "#0f0" must never produce NaN');
  assert.ok(gp.f32[12] < 0.01 && gp.f32[13] > 0.99 && gp.f32[14] < 0.01, `string color "#0f0" must unpack to linear green, got [${gp.f32[12]}, ${gp.f32[13]}, ${gp.f32[14]}]`);
  assert.ok(Math.abs(gp.f32[0] - 0.25) < 1e-5, `size [4,1,4] must set invRow0.x = 1/4 = 0.25, got ${gp.f32[0]}`);
  assert.ok(Math.abs(gp.f32[5] - 1.0) < 1e-5, `size [4,1,4] must set invRow1.y = 1/1 = 1.0, got ${gp.f32[5]}`);
  assert.ok(Math.abs(gp.f32[10] - 0.25) < 1e-5, `size [4,1,4] must set invRow2.z = 1/4 = 0.25, got ${gp.f32[10]}`);

  // Renderer setDecals with all 4 textures uploads them into existing MaterialTextures (0 extra sampled textures!)
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false, shadows: false });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  const plain = createScene({ preset: 'studio', bloomStrength: 0, vignette: 0 });
  plain.add('floor', geom.plane(10, 10), { color: '#888888', roughness: 0.7 });
  await r.setScene(plain);
  await r.setDecals([{
    id: 'tex_d',
    pos: [0, 0, 0],
    size: [4, 1, 4],
    color: '#0f0',
    roughness: 0.3,
    metallic: 0.5,
    normalStrength: 1.5,
    emissive: '#331100',
    baseColorTexture: albTex,
    normalTexture: nrmTex,
    metallicRoughnessTexture: mrTex,
    emissiveTexture: emTex,
  }]);
  await r.whenReady();
  r.render(CAMERA, 0.02, { force: true });
  const d0 = r._ext?.state?.decals?.getDecal('tex_d');
  assert.ok(d0, 'decal registered in DecalManager');
  assert.ok(d0.layerIndex >= 0 && d0.layerIndex !== 0xffffffff, `decal textures must upload into MaterialTextures atlas (got layerIndex=${d0.layerIndex})`);
  assert.ok((d0.texFlags & 15) === 15, `all 4 decal texture flags (albedo|normal|mr|emissive) must be active (got ${d0.texFlags})`);
  // mainScene group 0 stays strictly at 12 sampled textures (0 extra!)
  const mainSceneTexSlots = r._pipes.layouts.mainScene.entries.filter((e) => e.texture).length;
  assert.equal(mainSceneTexSlots, 12, 'mainScene Group 0 stays at 12 sampled textures (0 extra for decals)');
  r.dispose();
});

test('7.2b: 0-lamp scene clusters decals after 2 MiB sun-tile reserve, injects surface decals before lighting across all surface routes, disables post-decals overlay, preserves cold boot & patch anchors, and validates WGSL on Naga 31.0.1', async () => {
  // 1. Cluster buffer layout constants reserve 2 MiB for branch frag's sun tiles at entry 4610
  assert.equal(shadersCore.CLUSTER_COUNT, 4608);
  assert.equal(shadersCore.CLUSTER_SUN_TILE_START, 4610, 'sun-tile reserve starts at entry 4610');
  assert.equal(shadersCore.CLUSTER_SUN_TILE_BYTES, 2 * 1024 * 1024, 'sun-tile reserve is exact 2 MiB');
  assert.ok(shadersCore.CLUSTER_DECAL_GRID_OFFSET >= 4610 + 262144, 'decal cluster grid placed AFTER the 2 MiB sun-tile reserve');

  // 2. Render a 0-lamp scene with decals & verify:
  //    (a) cluster-decals compute pass runs even with 0 lamps
  //    (b) _clusterBuffer is enlarged to hold sun-tile reserve + decal grid
  //    (c) post-decals overlay does NOT run
  //    (d) opaque draws bind @group(3) @binding(11) uniform buffer <= 16384 B
  log.calls.length = 0;
  log.errors.length = 0;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false, shadows: true });
  await r.init(canvas(160, 90), { width: 160, height: 90 });

  assert.ok(
    r._clusterBuffer.size >= (shadersCore.CLUSTER_DECAL_GRID_OFFSET + shadersCore.CLUSTER_COUNT) * 8,
    `_clusterBuffer (${r._clusterBuffer.size} B) must include light clusters + 2 MiB sun-tile reserve + decal cluster grid`,
  );

  const sc = createScene({ preset: 'outdoor', bloomStrength: 0, vignette: 0 });
  sc.add('floor', geom.plane(12, 12), { color: '#777777', roughness: 0.7 }, { layerMask: 1 });
  sc.add('other', geom.bevelBox(1, 1, 1), { color: '#888888', roughness: 0.5 }, { pos: [3, 0.5, 0], layerMask: 2 });
  const customMat = defineMaterial(({ vec3 }) => ({
    color: vec3(0.5, 0.5, 0.5),
    roughness: 0.6,
    metallic: 0.0,
  }), { name: 'cf_decal_recv' });
  sc.add('custom_box', geom.bevelBox(1, 1, 1), customMat, { pos: [-2, 0.5, 0] });
  sc.addDecal({
    id: 'sun_decal',
    pos: [0, 0.05, 0],
    size: [4, 1, 4],
    color: '#0f0',
    opacity: 0.9,
    roughness: 0.2,
    metallic: 0.8,
    emissive: '#002200',
    layerMask: 1,
  });

  // Explicitly 0 lamps!
  assert.equal(sc.lights.length, 0, 'test scene has 0 lamps');

  // Spy on compute passes (fake-gpu log.calls records render draws only)
  const computeLabels = [];
  const origEnc = r.device.createCommandEncoder.bind(r.device);
  r.device.createCommandEncoder = (d) => {
    const enc = origEnc(d);
    const origCp = enc.beginComputePass.bind(enc);
    enc.beginComputePass = (cd) => {
      if (cd?.label) computeLabels.push(cd.label);
      return origCp(cd);
    };
    return enc;
  };

  // Attach biome streaming terrain too
  const terrain = new CdlodTerrainGpuPass(r, { id: 'decal_biome_t', tileResolution: 9, maxPatches: 16 });
  terrain.uploadPatches(new Float32Array(12), 1);

  await r.setScene(sc);
  await r.whenReady();

  log.calls.length = 0;
  log.errors.length = 0;
  computeLabels.length = 0;
  assert.equal(r.render(CAMERA, 0.05, { force: true }), true);
  const frame1Computes = [...computeLabels];
  await r.whenReady();
  log.calls.length = 0;
  log.errors.length = 0;
  computeLabels.length = 0;
  assert.equal(r.render({ eye: [0.2, 3.1, 6.8], target: [0, 0.5, 0] }, 0.07, { force: true }), true);

  const calls = [...log.calls];
  assert.deepEqual(log.errors, [], `zero fake-GPU errors with 0-lamp surface decals (got: ${log.errors.join('; ')})`);

  const passLabels = new Set(calls.map((c) => c.pass?.label).filter(Boolean));
  assert.equal(passLabels.has('post-decals'), false, 'bogus post-composite post-decals overlay must NOT run for surface decals');
  assert.ok(
    frame1Computes.includes('cluster-decals'),
    `0-lamp scene dispatches cluster-decals on frame 0 (got: ${frame1Computes.join(', ')})`,
  );
  assert.ok(
    computeLabels.includes('cluster-decals'),
    `0-lamp scene with decals must re-dispatch cluster-decals when camera moves (got: ${computeLabels.join(', ')})`,
  );

  // Check opaque draws bind @group(3) @binding(11) uniform buffer <= 16384 B and shader applies decals before lighting
  const opaqueDraws = calls.filter((c) => (c.pass?.label === 'hdr-opaque' || c.pass?.label === 'direct-opaque') && c.kind === 'drawIndexed');
  assert.ok(opaqueDraws.length > 0, 'opaque surface draws executed');
  const decalDraw = opaqueDraws.find((c) => {
    const b11 = c.groups[3]?.entries?.find((e) => e.binding === 11);
    return Boolean(b11?.resource?.buffer);
  });
  assert.ok(decalDraw, 'opaque PBR draw binds u_decals at @group(3) @binding(11)');
  const decalBuf = decalDraw.groups[3].entries.find((e) => e.binding === 11).resource.buffer;
  assert.ok(decalBuf.size <= 16384, `u_decals uniform buffer (${decalBuf.size} B) must stay <= 16,384 B guaranteed WebGPU 1.0 limit`);
  const fsCode = decalDraw.pipeline?.d?.fragment?.module?.code || '';
  assert.ok(fsCode.includes('fn g4ApplyDecals('), 'surface shader includes g4ApplyDecals');
  const shadeBody = fsCode.slice(fsCode.indexOf('fn shadePbrSurfaceEx('));
  assert.ok(shadeBody.indexOf('g4ApplyDecals(') > 0 && shadeBody.indexOf('g4ApplyDecals(') < shadeBody.indexOf('evalBrdfFast('), 'decals apply BEFORE direct PBR lighting');

  // Verify biome terrain pass also binds @group(3) @binding(11) and injects decals
  const terrainDraw = opaqueDraws.find((c) => c.pipeline?.d?.fragment?.entryPoint?.startsWith('fs_terrain'));
  assert.ok(terrainDraw, 'biome terrain rendered');
  assert.ok(terrainDraw.groups[3]?.entries?.some((e) => e.binding === 11), 'biome terrain binds u_decals at @group(3) @binding(11)');
  assert.ok((terrainDraw.pipeline?.d?.fragment?.module?.code || '').includes('fn g4ApplyDecals('), 'biome terrain shader includes g4ApplyDecals');

  // Verify toggling decals OFF restores lean cold shader (<= 9,000 chars) & removes @group(3)
  await r.setDecals([]);
  await r.whenReady();
  const coldSimple = createScene({ preset: 'outdoor', fogDensity: 0, cloudCoverage: 0, bloomStrength: 0, vignette: 0, shadowStrength: 0 });
  coldSimple.add('ball', geom.sphere(1), { color: '#cc6633', roughness: 0.4 });
  terrain.dispose();
  await r.setScene(coldSimple);
  await r.whenReady();
  log.calls.length = 0;
  r.render(CAMERA, 0.1, { force: true });
  const coldDraw = log.calls.find((c) => c.pass?.label === 'direct-opaque' && c.kind === 'drawIndexed');
  assert.ok(coldDraw, 'cold scene uses direct-opaque fast path');
  const coldCode = coldDraw.pipeline?.d?.fragment?.module?.code || '';
  assert.ok(coldCode.length <= 9000, `cold startup shader without decals must stay <= 9000 chars (got ${coldCode.length})`);
  assert.equal(coldCode.includes('g4ApplyDecals'), false, 'cold startup shader must NOT contain decal code when decals are off');

  // 3. Verify WGSL patcher compatibility (light-cookies + SSSS + strands + decals) & Naga 31.0.1 validation!
  const { injectSurfaceDecalsWgsl, CLUSTER_DECALS_WGSL } = await import('../src/gpu/ltc-decals.mjs');
  assert.equal(typeof injectSurfaceDecalsWgsl, 'function', 'injectSurfaceDecalsWgsl exported');
  assert.equal(typeof CLUSTER_DECALS_WGSL, 'string', 'CLUSTER_DECALS_WGSL exported');

  const fieldMat = defineMaterial(({ vec3 }) => ({ color: vec3(0.4, 0.5, 0.6), roughness: 0.4, metallic: 0.1 }), { name: 'test_f' });
  const fieldWgsl = extraShaders.buildCustomFieldPbrWgsl(fieldMat.fieldGraph.wgsl, 'mesh');
  const terrainFieldWgsl = buildCdlodTerrainFieldWgsl(fieldMat);

  // Combined patcher order: light-cookies -> strands -> decals -> SSSS (exact Pipelines/SsssPass order!)
  const combinedAll = injectSsssDiffWgsl(injectSurfaceDecalsWgsl(injectSunVisWgsl(injectLightExtWgsl(shadersCore.PBR_MESH_WGSL))));
  assert.ok(combinedAll.includes('fn evalLightExtMod('), 'light-cookies anchor intact with decals');
  assert.ok(combinedAll.includes('fn evalSunVis('), 'strands DOM anchor intact with decals');
  assert.ok(combinedAll.includes('fn g4ApplyDecals('), 'decals injected alongside cookies+strands+SSSS');
  assert.ok(combinedAll.includes('G4SsssOut'), 'SSSS diff patcher anchor intact with decals');

  const variants = [
    ['cluster_decals', CLUSTER_DECALS_WGSL],
    ['pbr_mesh_decals', injectSurfaceDecalsWgsl(shadersCore.PBR_MESH_WGSL)],
    ['pbr_skinned_decals', injectSurfaceDecalsWgsl(extraShaders.PBR_MESH_SKINNED_WGSL)],
    ['pbr_scatter_decals', injectSurfaceDecalsWgsl(extraShaders.PBR_SCATTER_WGSL)],
    ['pbr_culled_decals', injectSurfaceDecalsWgsl(PBR_MESH_CULLED_WGSL)],
    ['field_mesh_decals', injectSurfaceDecalsWgsl(fieldWgsl)],
    ['terrain_biome_decals', injectSurfaceDecalsWgsl(CDLOD_TERRAIN_WGSL)],
    ['terrain_pbr_decals', injectSurfaceDecalsWgsl(CDLOD_TERRAIN_PBR_WGSL)],
    ['terrain_field_decals', injectSurfaceDecalsWgsl(terrainFieldWgsl)],
    ['meshlet_fwd_decals', injectSurfaceDecalsWgsl(MESHLET_RENDER_WGSL)],
    ['visbuf_mrt_decals', injectSurfaceDecalsWgsl(VISBUF_RESOLVE_WGSL)],
    ['visbuf_direct_decals', injectSurfaceDecalsWgsl(VISBUF_RESOLVE_DIRECT_WGSL)],
    ['visbuf_direct_sky_decals', injectSurfaceDecalsWgsl(VISBUF_RESOLVE_DIRECT_SKY_WGSL)],
    ['combined_lx_sv_dc_ssss', combinedAll],
    ['legacy_decal_overlay', DECAL_OVERLAY_WGSL],
    ['legacy_decal_apply', `@group(0)@binding(0)var<storage,read>clusterGrid:array<vec2u>;@group(0)@binding(1)var<storage,read>clusterIndices:array<u32>;@group(0)@binding(2)var<storage,read>decals:array<DecalGpu>;\n${DECAL_APPLY_WGSL}`],
  ];
  for (const [name, src] of variants) {
    if (name !== 'cluster_decals' && !name.startsWith('legacy_')) {
      assert.ok(src.includes('fn g4ApplyDecals('), `${name} must contain g4ApplyDecals`);
    }
  }

  // Validate every WGSL variant on live Rust Naga if installed in cache
  const nagaBin = path.join(os.homedir(), '.gelatin-cache', 'naga', 'bin', process.platform === 'win32' ? 'naga.exe' : 'naga');
  if (fs.existsSync(nagaBin)) {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'g4-decals-naga-'));
    try {
      for (const [name, src] of variants) {
        const f = path.join(tmpDir, `${name}.wgsl`);
        fs.writeFileSync(f, src, 'utf8');
        try {
          execFileSync(nagaBin, [f], { stdio: 'pipe' });
        } catch (err) {
          assert.fail(`Naga rejected ${name}.wgsl:\n${err.stderr?.toString() || err.message}`);
        }
      }
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  }

  r.dispose();
});

test('7.2c: WebGL 2 and Software backends warn once cleanly when decals are used', () => {
  assert.equal(supports('webgl2', 'decals'), false, 'WebGL 2 marks decals unsupported');
  assert.equal(supports('software', 'decals'), false, 'Software marks decals unsupported');

  const sc = createScene({ preset: 'studio' });
  sc.add('floor', geom.plane(4, 4), { color: '#777' });
  sc.addDecal({ id: 'd1', pos: [0, 0, 0], size: [1, 1, 1], color: '#0f0' });

  assert.ok(collectOmittedFeatures('webgl2', sc).includes('decals'), 'WebGL 2 collectOmittedFeatures lists decals');
  assert.ok(collectOmittedFeatures('software', sc).includes('decals'), 'Software collectOmittedFeatures lists decals');

  const hiddenOnly = createScene({ preset: 'studio' });
  hiddenOnly.add('floor', geom.plane(4, 4), { color: '#777' });
  hiddenOnly.addDecal({ id: 'd_off', pos: [0, 0, 0], size: [1, 1, 1], color: '#0f0', visible: false });
  assert.equal(collectOmittedFeatures('webgl2', hiddenOnly).includes('decals'), false, 'hidden-only decals do not trigger WebGL 2 omitted feature warning');

  const warns = [];
  const orig = console.warn;
  console.warn = (...a) => warns.push(a.join(' '));
  try {
    warnScene('webgl2', sc);
    warnScene('webgl2', sc);
  } finally {
    console.warn = orig;
  }
  const decalWarns = warns.filter((w) => w.includes('"decals"'));
  assert.equal(decalWarns.length, 1, `warnScene emits decals warning once (got ${decalWarns.length}: ${warns.join(' | ')})`);
});

test('7.2d: all remaining surface routes (skinned, scatter, culled, PBR/field terrain, forward & VisBuffer meshlets) bind u_decals <= 16 KB with 0 extra textures/storage buffers and 0 GPU errors', async () => {
  log.calls.length = 0;
  log.errors.length = 0;

  // 1. Skinned + Scatter + PBR terrain + defineMaterial terrain + Forward meshlet + VisBuffer meshlet
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false, shadows: false });
  await r.init(canvas(160, 90), { width: 160, height: 90 });

  const sc = createScene({ preset: 'outdoor', bloomStrength: 0, vignette: 0 });
  sc.add('floor', geom.plane(10, 10), { color: '#777', roughness: 0.7 });

  // Skinned triangle mesh (1 joint)
  const skMesh = geom.bevelBox(1, 1, 1);
  const vCount = skMesh.positions.length / 3;
  skMesh.joints = new Uint16Array(vCount * 4);
  skMesh.weights = new Float32Array(vCount * 4);
  for (let i = 0; i < vCount; i++) skMesh.weights[i * 4] = 1;
  sc.addSkin({ id: 'hero_rig', jointCount: 1 });
  sc.add('sk_box', skMesh, { color: '#998877', roughness: 0.5 }, { pos: [-2, 0.5, 0], skinIndex: 0 });

  // Scatter layer
  sc.addScatter('grass_decal', geom.bevelBox(0.2, 0.4, 0.2), { color: '#448844', roughness: 0.8 }, packCompactScatter([
    { pos: [1, 0.2, 0], scale: 1 },
    { pos: [1.5, 0.2, 0.5], scale: 1 },
  ]), 2);

  sc.addDecal({ id: 'route_decal', pos: [0, 0.2, 0], size: [8, 4, 8], color: '#00ff44', opacity: 0.9, roughness: 0.3, metallic: 0.4 });
  await r.setScene(sc);
  await r.whenReady();

  // Check vertex-skinned (`vs_pbr_mesh_skinned`) + scatter BEFORE meshlet preShadow auto-enables PreSkinSystem
  log.calls.length = 0;
  log.errors.length = 0;
  r.render(CAMERA, 0.03, { force: true });
  await r.whenReady();
  log.calls.length = 0;
  log.errors.length = 0;
  r.render(CAMERA, 0.04, { force: true });
  assert.deepEqual(log.errors, [], `zero fake-GPU errors on vertex-skinned + scatter with decals (got: ${log.errors.join('; ')})`);
  const hasDecalB11 = (c) => Boolean(c.groups?.[3]?.entries?.some((e) => e.binding === 11 && e.resource?.buffer?.size <= 16384));
  const hasDecalFn = (c) => (c.pipeline?.d?.fragment?.module?.code || '').includes('fn g4ApplyDecals(');
  const skinnedDraw = log.calls.find((c) => c.pipeline?.d?.vertex?.entryPoint === 'vs_pbr_mesh_skinned' && hasDecalB11(c) && hasDecalFn(c));
  const scatterDraw = log.calls.find((c) => c.pipeline?.d?.vertex?.entryPoint === 'vs_pbr_scatter' && hasDecalB11(c) && hasDecalFn(c));
  assert.ok(skinnedDraw, 'vertex-skinned mesh route binds u_decals at @group(3) @binding(11) and injects g4ApplyDecals');
  assert.ok(scatterDraw, 'scatter route binds u_decals at @group(3) @binding(11) and injects g4ApplyDecals');

  // Now attach PBR terrain, defineMaterial terrain, Forward meshlet, and VisBuffer meshlet (also exercises PreSkinSystem!)
  const pbrTerrain = new CdlodTerrainGpuPass(r, { id: 'decal_pbr_t', tileResolution: 9, maxPatches: 16, material: { color: '#778866', roughness: 0.7 } });
  pbrTerrain.uploadPatches(new Float32Array(12), 1);

  const fieldMat = defineMaterial(({ vec3 }) => ({ color: vec3(0.45, 0.5, 0.4), roughness: 0.65, metallic: 0.05 }), { name: 'decal_tf' });
  const fieldTerrain = new CdlodTerrainGpuPass(r, { id: 'decal_field_t', tileResolution: 9, maxPatches: 16, material: fieldMat });
  fieldTerrain.uploadPatches(new Float32Array(12), 1);

  const meshAsset = buildMeshletHierarchy(geom.sphere(1, 16, 12), { forceJs: true });
  const rtFwd = attachMeshletRuntime(r, { id: 'dc_mfwd', assets: [meshAsset], instances: [{ pos: [0, 1, -1] }], visBuffer: false });
  const rtVis = attachMeshletRuntime(r, { id: 'dc_mvis', assets: [meshAsset], instances: [{ pos: [2, 1, -1] }], visBuffer: true });

  await Promise.all([r.whenReady(), pbrTerrain.whenReady(), fieldTerrain.whenReady()]);
  log.calls.length = 0;
  log.errors.length = 0;
  r.render(CAMERA, 0.05, { force: true });
  await r.whenReady();
  log.calls.length = 0;
  log.errors.length = 0;
  r.render(CAMERA, 0.07, { force: true });

  assert.deepEqual(log.errors, [], `zero fake-GPU errors across pre-skinned/scatter/terrain/meshlet/visbuf routes (got: ${log.errors.join('; ')})`);
  const calls = [...log.calls];

  const terrainDraws = calls.filter((c) => c.pipeline?.d?.vertex?.entryPoint === 'vs_terrain' && hasDecalB11(c) && hasDecalFn(c));
  const pbrTerrainDraw = terrainDraws.find((c) => !(c.pipeline?.d?.fragment?.module?.code || '').includes('evalCfCore'));
  const fieldTerrainDraw = terrainDraws.find((c) => (c.pipeline?.d?.fragment?.module?.code || '').includes('evalCfCore'));
  const fwdMeshletDraw = calls.find((c) => c.pipeline?.d?.fragment?.entryPoint?.startsWith('fs_meshlet') && hasDecalB11(c) && hasDecalFn(c));
  const visBufResolveDraw = calls.find((c) => c.pipeline?.d?.fragment?.entryPoint === 'fs_visbuf_resolve' && hasDecalB11(c) && hasDecalFn(c));

  assert.ok(pbrTerrainDraw, 'PBR CDLOD terrain route binds u_decals at @group(3) @binding(11) and injects g4ApplyDecals');
  assert.ok(fieldTerrainDraw, 'defineMaterial CDLOD terrain route binds u_decals at @group(3) @binding(11) and injects g4ApplyDecals');
  assert.ok(fwdMeshletDraw, 'forward meshlet route binds u_decals at @group(3) @binding(11) and injects g4ApplyDecals');
  assert.ok(visBufResolveDraw, 'VisBuffer resolve route binds u_decals at @group(3) @binding(11) and injects g4ApplyDecals');

  // Verify VisBuffer resolve stays strictly within WebGPU 1.0 baseline limits (<= 16 textures, <= 8 storage buffers)!
  const visBgls = visBufResolveDraw.pipeline?.d?.layout?.d?.bindGroupLayouts ?? [];
  let visFragTex = 0, visFragSto = 0;
  for (const bgl of visBgls) {
    for (const e of bgl?.entries ?? []) {
      if ((e.visibility & GPUShaderStage.FRAGMENT) === 0) continue;
      if (e.texture) visFragTex++;
      if (e.buffer?.type === 'read-only-storage' || e.buffer?.type === 'storage') visFragSto++;
    }
  }
  assert.ok(visFragTex <= 16, `VisBuffer resolve fragment sampled textures (${visFragTex}) must be <= 16`);
  assert.ok(visFragSto <= 8, `VisBuffer resolve fragment storage buffers (${visFragSto}) must be <= 8`);

  rtFwd.dispose();
  rtVis.dispose();
  pbrTerrain.dispose();
  fieldTerrain.dispose();
  r.dispose();

  // 2. Culled large scene (`gpuCull: true`) with decals
  const rc = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false, shadows: false, gpuCull: true });
  await rc.init(canvas(160, 90), { width: 160, height: 90 });
  const scCull = createScene({ preset: 'outdoor', bloomStrength: 0, vignette: 0 });
  for (let i = 0; i < 4; i++) scCull.add(`c_${i}`, geom.bevelBox(1, 1, 1), { color: '#888', roughness: 0.6 }, { pos: [i * 1.5 - 2, 0.5, 0] });
  scCull.addDecal({ id: 'cull_decal', pos: [0, 0.5, 0], size: [6, 2, 6], color: '#0f0' });
  await rc.setScene(scCull);
  await rc.whenReady();
  log.calls.length = 0;
  log.errors.length = 0;
  rc.render(CAMERA, 0.1, { force: true });
  await rc.whenReady();
  log.calls.length = 0;
  log.errors.length = 0;
  rc.render(CAMERA, 0.12, { force: true });
  assert.deepEqual(log.errors, [], `zero fake-GPU errors on gpuCull:true route with decals (got: ${log.errors.join('; ')})`);
  const cullDraw = log.calls.find((c) => hasDecalB11(c) && hasDecalFn(c));
  assert.ok(cullDraw, 'gpuCull:true route binds u_decals at @group(3) @binding(11) and injects g4ApplyDecals');
  rc.dispose();

  // 3. Verify viewer.setDecals() on Software fallback warns cleanly without throwing
  const vWarns = [];
  const origWarn = console.warn;
  const hadImageData = 'ImageData' in globalThis;
  const origImageData = globalThis.ImageData;
  if (!hadImageData) globalThis.ImageData = class ImageData { constructor(d, w, h) { this.data = d; this.width = w; this.height = h; } };
  console.warn = (...a) => vWarns.push(a.join(' '));
  try {
    const swCanvas = {
      tagName: 'CANVAS',
      width: 64, height: 64, style: {}, clientWidth: 64, clientHeight: 64,
      setAttribute() {},
      getContext(kind) {
        if (kind === '2d') {
          return {
            createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4), width: w, height: h }),
            putImageData() {},
            clearRect() {},
            fillRect() {},
          };
        }
        return null;
      },
      addEventListener() {}, removeEventListener() {},
      getBoundingClientRect: () => ({ left: 0, top: 0, width: 64, height: 64 }),
    };
    const v = await mountViewer(swCanvas, createScene({ preset: 'studio' }), {
      backend: 'software',
      camera: CAMERA,
      autoRender: false,
      controls: false,
    });
    assert.equal(typeof v.setDecals, 'function', 'mountViewer exposes setDecals()');
    await v.setDecals([{ id: 'sw_d', pos: [0, 0, 0], size: [2, 1, 2], color: '#0f0' }]);
    await v.setDecals([{ id: 'sw_d', pos: [0, 0, 0], size: [2, 1, 2], color: '#0f0' }]);
    v.dispose();
  } finally {
    console.warn = origWarn;
    if (!hadImageData) delete globalThis.ImageData;
    else globalThis.ImageData = origImageData;
  }
  assert.ok(vWarns.some((w) => w.includes('"decals"')), `viewer.setDecals on Software backend warns cleanly (got: ${vWarns.join(' | ')})`);
});
