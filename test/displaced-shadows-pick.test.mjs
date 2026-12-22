// Stage 5 Wave 2 — Item 5.3 (Fixes F27): Displaced surfaces cast the right shadow, depth prepass, and pick silhouette.
// Verifies ordinary meshes, skinned meshes (vertex-skinned + PreSkin), and scattered plants with defineMaterial({ positionOffset })
// across sun shadows, local lamp shadows, depth prepass (plain + clipped), and picking — plus RTE world-space displacement,
// live uniform / time shadow invalidation, undisplaced zero-overhead control, and live Rust Naga 31.0.1 WGSL validation.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { canvas, devices, install, log, memory } from './helpers/fake-gpu.mjs';
import { createScene, defineMaterial, geom, packCompactScatter } from '../src/index.mjs';
import { add, mul, sin, vec3 } from '../src/field/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import { buildLeanDirectPbrWgsl, traitBits } from '../src/gpu/pbr-include.mjs';

install();

const HERE = path.dirname(fileURLToPath(import.meta.url));
const BRIDGE_LOADER = [
  path.resolve(HERE, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs'),
  path.resolve(HERE, '../../../gelatin-three-bridge/src/glsl-bridge-loader.mjs'),
].find((p) => fs.existsSync(p)) ?? null;
const CAMERA = { eye: [0, 3, 10], target: [0, 0.5, 0] };

function addNineLampsWithShadow(scene) {
  for (let i = 0; i < 9; i++) {
    scene.addLight({
      type: 'point',
      pos: [(i - 4) * 1.6, 3.5, 2],
      color: '#ffffff',
      intensity: 2.5,
      range: 18,
      castShadow: i === 0,
    });
  }
}

function drawnPickIdsFromCall(c) {
  const inst = c.groups[1]?.entries?.find((e) => e.binding === 0)?.resource?.buffer;
  if (!inst) return [];
  const u32 = new Uint32Array(inst.mem.buffer, inst.mem.byteOffset, inst.mem.byteLength >> 2);
  const firstInstance = c.args[4] ?? 0;
  const instances = c.args[1] ?? 1;
  const ids = [];
  for (let i = firstInstance; i < firstInstance + instances; i++) {
    ids.push(u32[i * 16 + 15]);
  }
  return ids;
}

function vertexCodeOf(c) {
  return c?.pipeline?.d?.vertex?.module?.code ?? '';
}

function fragmentCodeOf(c) {
  return c?.pipeline?.d?.fragment?.module?.code ?? '';
}

function callsByPassLabel(prefix) {
  return log.calls.filter((c) => typeof c.pass?.label === 'string' && c.pass.label.startsWith(prefix));
}

function depthPrepassCalls(r) {
  return log.calls.filter((c) => (c.pass?.colorAttachments?.length ?? 0) === 0 && c.pass?.depthStencilAttachment?.view === r._rt.dv);
}

function pickCalls(r) {
  return log.calls.filter((c) => c.pass?.colorAttachments?.[0]?.view === r._rt.pkv);
}

function makeSkinnedBox() {
  const base = geom.bevelBox(0.8, 1.2, 0.8);
  const vc = Math.floor(base.positions.length / 3);
  const joints = new Uint16Array(vc * 4);
  const weights = new Float32Array(vc * 4);
  for (let i = 0; i < vc; i++) weights[i * 4] = 1;
  return { ...base, joints, weights };
}

function assertWebGpu10Limits(name, wgsl) {
  assert.ok(!/atomic\s*<\s*u64\s*>/.test(wgsl), `${name} must not use atomic<u64>`);
  const storageBufs = (wgsl.match(/var<\s*storage\b/g) ?? []).length;
  const sampledTexs = (wgsl.match(/\btexture_(?:1d|2d|2d_array|3d|cube|cube_array|depth_2d|depth_2d_array)\b/g) ?? []).length;
  const uniformBufs = (wgsl.match(/var<\s*uniform\b/g) ?? []).length;
  assert.ok(storageBufs <= 8, `${name} storage buffers ${storageBufs} > 8`);
  assert.ok(sampledTexs <= 16, `${name} sampled textures ${sampledTexs} > 16`);
  assert.ok(uniformBufs <= 12, `${name} uniform buffers ${uniformBufs} > 12`);
}

test('Item 5.3a: ordinary displaced meshes (local + world RTE) use displaced vertex shaders in sun shadows, local shadows, Z-prepass (plain + clipped), and picking while undisplaced meshes stay untouched', async () => {
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  const dev = devices[beforeDev];

  const dispLocalMat = defineMaterial((f) => {
    const amp = f.uniform('amp', 0.35);
    return {
      color: vec3(0.7, 0.4, 0.3),
      positionOffset: vec3(0, mul(sin(f.pos.x), amp), 0),
    };
  });
  const dispWorldMat = defineMaterial((f) => {
    const wave = f.uniform('wave', 0.25);
    return {
      color: vec3(0.3, 0.6, 0.8),
      positionOffset: vec3(0, mul(sin(f.pos.z), wave), 0),
      displacementSpace: 'world',
    };
  });
  const colorOnlyFieldMat = defineMaterial((f) => ({
    color: vec3(0.4, 0.8, 0.4),
    roughness: f.uniform('r', 0.4),
  }));

  const scene = createScene({ preset: 'outdoor', bloomStrength: 0.2, vignette: 0 });
  addNineLampsWithShadow(scene);
  scene.add('disp_local', geom.sphere(0.6, 12, 8), dispLocalMat, { pos: [-2.5, 0.8, 0] });
  scene.add('disp_world', geom.bevelBox(1, 1, 1), dispWorldMat, { pos: [0, 0.8, 0] });
  scene.add('plain_mesh', geom.bevelBox(0.9, 0.9, 0.9), { color: '#cccccc' }, { pos: [2.5, 0.8, 0] });
  scene.add('field_no_disp', geom.sphere(0.5, 10, 6), colorOnlyFieldMat, { pos: [4.5, 0.8, 0] });

  await r.setScene(scene);
  await r.whenReady();
  r.render(CAMERA, 0.01, { force: true });
  await r.whenReady();

  const recLocal = r._world.records.byId.get('disp_local');
  const recWorld = r._world.records.byId.get('disp_world');
  const recPlain = r._world.records.byId.get('plain_mesh');
  const recColorOnly = r._world.records.byId.get('field_no_disp');

  // Force shadow + depth refresh and record draw calls
  r._sunShadowInvalid = true;
  r._localShadowInvalid = true;
  log.calls.length = 0;
  log.errors.length = 0;
  r.render(CAMERA, 0.02, { force: true });
  assert.deepEqual(log.errors, [], 'main render with displaced shadows & Z-prepass has zero fake-gpu errors');

  const mapByPid = (calls) => {
    const out = new Map();
    for (const c of calls) for (const pid of drawnPickIdsFromCall(c)) out.set(pid, c);
    return out;
  };

  // 1. Sun shadow cascade 0
  const sunMap = mapByPid(callsByPassLabel('sun-shadow-c0'));
  assert.ok(sunMap.has(recLocal.pickId), 'local displaced mesh drawn in sun shadow');
  assert.ok(sunMap.has(recWorld.pickId), 'world displaced mesh drawn in sun shadow');
  assert.ok(sunMap.has(recPlain.pickId), 'plain mesh drawn in sun shadow');
  assert.ok(sunMap.has(recColorOnly.pickId), 'color-only field mesh drawn in sun shadow');

  const sunLocal = sunMap.get(recLocal.pickId);
  const sunWorld = sunMap.get(recWorld.pickId);
  assert.ok(vertexCodeOf(sunLocal).includes('g4_eval_vertex'), 'local displaced sun shadow shader must evaluate g4_eval_vertex');
  assert.ok(vertexCodeOf(sunLocal).includes('u_g4f'), 'local displaced sun shadow shader must read live u_g4f uniforms');
  assert.equal(sunLocal.groups[2], recLocal.material.uniformGroup, 'local displaced sun shadow must bind @group(2) uniformGroup');
  assert.ok(vertexCodeOf(sunWorld).includes('g4_eval_vertex'), 'world displaced sun shadow shader must evaluate g4_eval_vertex');
  assert.ok(vertexCodeOf(sunWorld).includes('u_frame.rteOrigin.xyz'), 'world displaced sun shadow must apply u_frame.rteOrigin.xyz');
  assert.equal(sunWorld.groups[2], recWorld.material.uniformGroup, 'world displaced sun shadow must bind @group(2) uniformGroup');

  // Undisplaced controls must NOT use displaced shadow shaders
  assert.equal(vertexCodeOf(sunMap.get(recPlain.pickId)).includes('g4_eval_vertex'), false, 'plain mesh stays on undisplaced sun shadow');
  assert.equal(vertexCodeOf(sunMap.get(recColorOnly.pickId)).includes('g4_eval_vertex'), false, 'non-displaced defineMaterial stays on undisplaced sun shadow');

  // 2. Local lamp shadow
  const localShMap = mapByPid(callsByPassLabel('local-shadow-'));
  assert.ok(localShMap.has(recLocal.pickId), 'local displaced mesh drawn in local lamp shadow');
  assert.ok(localShMap.has(recWorld.pickId), 'world displaced mesh drawn in local lamp shadow');
  assert.ok(vertexCodeOf(localShMap.get(recLocal.pickId)).includes('g4_eval_vertex'), 'local lamp shadow must evaluate g4_eval_vertex');
  assert.equal(localShMap.get(recLocal.pickId).groups[2], recLocal.material.uniformGroup, 'local lamp shadow must bind @group(2)');
  assert.ok(vertexCodeOf(localShMap.get(recWorld.pickId)).includes('u_frame.rteOrigin.xyz'), 'world displaced local lamp shadow must apply rteOrigin');

  // 3. 9-lamp opaque Z-prepass
  const zMap = mapByPid(depthPrepassCalls(r));
  assert.ok(zMap.has(recLocal.pickId), 'local displaced mesh drawn in Z-prepass');
  assert.ok(zMap.has(recWorld.pickId), 'world displaced mesh drawn in Z-prepass');
  assert.ok(zMap.has(recPlain.pickId), 'plain mesh drawn in Z-prepass');
  assert.ok(vertexCodeOf(zMap.get(recLocal.pickId)).includes('g4_eval_vertex'), 'displaced Z-prepass must evaluate g4_eval_vertex');
  assert.equal(zMap.get(recLocal.pickId).groups[2], recLocal.material.uniformGroup, 'displaced Z-prepass must bind @group(2)');
  assert.ok(vertexCodeOf(zMap.get(recWorld.pickId)).includes('u_frame.rteOrigin.xyz'), 'world displaced Z-prepass must apply rteOrigin');
  assert.equal(vertexCodeOf(zMap.get(recPlain.pickId)).includes('g4_eval_vertex'), false, 'plain mesh stays on plain Z-prepass');

  // 4. Pick pass
  log.calls.length = 0;
  log.errors.length = 0;
  await r.pickAt(80, 45);
  assert.deepEqual(log.errors, [], 'pick() with displaced meshes has zero fake-gpu errors');
  const pkMap = mapByPid(pickCalls(r));
  assert.ok(pkMap.has(recLocal.pickId), 'local displaced mesh drawn in pick pass');
  assert.ok(pkMap.has(recWorld.pickId), 'world displaced mesh drawn in pick pass');
  assert.ok(vertexCodeOf(pkMap.get(recLocal.pickId)).includes('g4_eval_vertex'), 'displaced pick must evaluate g4_eval_vertex');
  assert.equal(pkMap.get(recLocal.pickId).groups[2], recLocal.material.uniformGroup, 'displaced pick must bind @group(2)');
  assert.ok(vertexCodeOf(pkMap.get(recWorld.pickId)).includes('u_frame.rteOrigin.xyz'), 'world displaced pick must apply rteOrigin');
  assert.equal(vertexCodeOf(pkMap.get(recPlain.pickId)).includes('g4_eval_vertex'), false, 'plain mesh stays on plain pick');
  assert.equal(vertexCodeOf(pkMap.get(recColorOnly.pickId)).includes('g4_eval_vertex'), false, 'non-displaced defineMaterial stays on plain pick');

  // 5. Clip planes: displaced sun shadow + local shadow + Z-prepass all switch to clip-aware displaced shaders
  r.setClipPlanes([[0, 1, 0, -0.2]]);
  r.render(CAMERA, 0.03, { force: true });
  await r.whenReady();
  r._sunShadowInvalid = true;
  r._localShadowInvalid = true;
  log.calls.length = 0;
  log.errors.length = 0;
  r.render(CAMERA, 0.04, { force: true });
  assert.deepEqual(log.errors, [], 'clipped displaced render has zero fake-gpu errors');

  const clipSun = mapByPid(callsByPassLabel('sun-shadow-c0')).get(recLocal.pickId);
  assert.ok(clipSun, 'clipped displaced sun shadow drawn');
  assert.ok(vertexCodeOf(clipSun).includes('g4_eval_vertex'), 'clipped displaced sun shadow evaluates g4_eval_vertex');
  assert.ok(fragmentCodeOf(clipSun).includes('evalClip'), 'clipped displaced sun shadow runs evalClip');
  assert.equal(clipSun.groups[2], recLocal.material.uniformGroup, 'clipped displaced sun shadow binds @group(2)');

  const clipZ = mapByPid(depthPrepassCalls(r)).get(recLocal.pickId);
  assert.ok(clipZ, 'clipped displaced Z-prepass drawn');
  assert.ok(vertexCodeOf(clipZ).includes('g4_eval_vertex'), 'clipped displaced Z-prepass evaluates g4_eval_vertex');
  assert.ok(fragmentCodeOf(clipZ).includes('evalClip'), 'clipped displaced Z-prepass runs evalClip');
  assert.equal(clipZ.groups[2], recLocal.material.uniformGroup, 'clipped displaced Z-prepass binds @group(2)');

  r.dispose();
  assert.deepEqual(memory(dev), { buffers: 0, textures: 0, bytes: 0 }, 'zero GPU memory leaks');
});

test('Item 5.3b: displaced scatter layers (opaque + alpha cutout) use displaced vertex shaders in sun shadows, local shadows, clipped shadows, and picking', async () => {
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  const dev = devices[beforeDev];

  const dispScatterOpaque = defineMaterial((f) => {
    const sway = f.uniform('sway', 0.4);
    return {
      color: vec3(0.25, 0.55, 0.2),
      positionOffset: vec3(mul(sin(f.pos.y), sway), 0, 0),
      displacementSpace: 'world',
    };
  });
  const dispScatterCutout = defineMaterial((f) => ({
    color: vec3(0.35, 0.65, 0.25),
    positionOffset: vec3(0, mul(f.pos.y, 0.15), 0),
  }), { layer: 'cutout', alphaCutoff: 0.5 });

  const scene = createScene({ preset: 'outdoor', bloomStrength: 0.1, vignette: 0 });
  scene.addLight({ type: 'point', pos: [0, 4, 2], color: '#ffffff', intensity: 3, range: 16, castShadow: true });
  scene.add('ground', geom.bevelBox(10, 0.2, 10), { color: '#777777' }, { pos: [0, -0.1, 0] });

  const records = packCompactScatter([{ pos: [0, 0, 0], scale: 1 }, { pos: [1.5, 0, 0], scale: 1 }]);
  const recordsCut = packCompactScatter([{ pos: [-1.5, 0, 0], scale: 1 }]);
  const recordsPlain = packCompactScatter([{ pos: [0, 0, -1.5], scale: 1 }]);

  scene.addScatter('plants_disp_opaque', geom.cylinder(0.2, 1.0, 8), dispScatterOpaque, records, 2, { castShadow: true });
  scene.addScatter('plants_disp_cutout', geom.bevelBox(0.5, 0.8, 0.1), dispScatterCutout, recordsCut, 1, { castShadow: true });
  scene.addScatter('plants_plain', geom.sphere(0.3, 8, 6), { color: '#446644' }, recordsPlain, 1, { castShadow: true });

  await r.setScene(scene);
  await r.whenReady();
  r.render(CAMERA, 0.01, { force: true });
  await r.whenReady();

  const scOpq = r._world.scatter.find((s) => s.id === 'plants_disp_opaque');
  const scCut = r._world.scatter.find((s) => s.id === 'plants_disp_cutout');
  const scPln = r._world.scatter.find((s) => s.id === 'plants_plain');
  assert.ok(scOpq && scCut && scPln, 'all 3 scatter layers exist');

  r._sunShadowInvalid = true;
  r._localShadowInvalid = true;
  log.calls.length = 0;
  log.errors.length = 0;
  r.render(CAMERA, 0.02, { force: true });
  assert.deepEqual(log.errors, [], 'displaced scatter shadow render has zero fake-gpu errors');

  const findScatterCall = (calls, bg1) => calls.find((c) => c.groups[1] === bg1);

  // Sun shadow cascade 0
  const sunCalls = callsByPassLabel('sun-shadow-c0');
  const cSunOpq = findScatterCall(sunCalls, scOpq.shadowGroup);
  const cSunCut = findScatterCall(sunCalls, scCut.shadowGroup);
  const cSunPln = findScatterCall(sunCalls, scPln.shadowGroup);
  assert.ok(cSunOpq, 'displaced opaque scatter drawn in sun shadow');
  assert.ok(cSunCut, 'displaced cutout scatter drawn in sun shadow');
  assert.ok(cSunPln, 'plain scatter drawn in sun shadow');
  assert.ok(vertexCodeOf(cSunOpq).includes('g4_eval_vertex'), 'displaced opaque scatter sun shadow must call g4_eval_vertex');
  assert.ok(vertexCodeOf(cSunOpq).includes('u_frame.rteOrigin.xyz'), 'world-space displaced scatter sun shadow must apply rteOrigin');
  assert.ok(vertexCodeOf(cSunOpq).includes('u_cull'), 'displaced scatter sun shadow must retain u_cull range check');
  assert.equal(cSunOpq.groups[2], scOpq.uniformGroup, 'displaced scatter sun shadow must bind @group(2) uniformGroup');
  assert.ok(vertexCodeOf(cSunCut).includes('g4_eval_vertex'), 'displaced cutout scatter sun shadow must call g4_eval_vertex');
  assert.equal(cSunCut.pipeline?.d?.fragment?.entryPoint, 'fs_shadow_cutout', 'displaced cutout scatter shadow must use fs_shadow_cutout');
  assert.equal(vertexCodeOf(cSunPln).includes('g4_eval_vertex'), false, 'plain scatter stays on undisplaced shadow shader');

  // Local lamp shadow
  const locCalls = callsByPassLabel('local-shadow-');
  const cLocOpq = findScatterCall(locCalls, scOpq.shadowGroup);
  assert.ok(cLocOpq, 'displaced scatter drawn in local lamp shadow');
  assert.ok(vertexCodeOf(cLocOpq).includes('g4_eval_vertex'), 'displaced scatter local shadow must call g4_eval_vertex');
  assert.equal(cLocOpq.groups[2], scOpq.uniformGroup, 'displaced scatter local shadow must bind @group(2)');

  // Clipped scatter shadow
  r.setClipPlanes([[0, 1, 0, -0.3]]);
  r.render(CAMERA, 0.03, { force: true });
  await r.whenReady();
  r._sunShadowInvalid = true;
  log.calls.length = 0;
  log.errors.length = 0;
  r.render(CAMERA, 0.04, { force: true });
  assert.deepEqual(log.errors, [], 'clipped displaced scatter shadow has zero fake-gpu errors');
  const cClipOpq = findScatterCall(callsByPassLabel('sun-shadow-c0'), scOpq.shadowGroup);
  assert.ok(cClipOpq && vertexCodeOf(cClipOpq).includes('g4_eval_vertex') && fragmentCodeOf(cClipOpq).includes('evalClip'), 'clipped displaced scatter shadow runs both g4_eval_vertex and evalClip');
  assert.equal(cClipOpq.groups[2], scOpq.uniformGroup, 'clipped displaced scatter shadow binds @group(2)');
  r.setClipPlanes([]);

  // Pick pass
  log.calls.length = 0;
  log.errors.length = 0;
  await r.pickAt(80, 45);
  assert.deepEqual(log.errors, [], 'pick() with displaced scatter has zero fake-gpu errors');
  const pkScCalls = pickCalls(r);
  const cPkOpq = findScatterCall(pkScCalls, scOpq.drawGroup);
  const cPkCut = findScatterCall(pkScCalls, scCut.drawGroup);
  const cPkPln = findScatterCall(pkScCalls, scPln.drawGroup);
  assert.ok(cPkOpq, 'displaced opaque scatter drawn in pick pass');
  assert.ok(cPkCut, 'displaced cutout scatter drawn in pick pass');
  assert.ok(cPkPln, 'plain scatter drawn in pick pass');
  assert.ok(vertexCodeOf(cPkOpq).includes('g4_eval_vertex'), 'displaced opaque scatter pick must call g4_eval_vertex');
  assert.ok(vertexCodeOf(cPkOpq).includes('visibleIndices'), 'displaced scatter pick must read visibleIndices');
  assert.equal(cPkOpq.groups[2], scOpq.uniformGroup, 'displaced scatter pick must bind @group(2) uniformGroup');
  assert.ok(vertexCodeOf(cPkCut).includes('g4_eval_vertex'), 'displaced cutout scatter pick must call g4_eval_vertex');
  assert.equal(cPkCut.pipeline?.d?.fragment?.entryPoint, 'fs_pick_cutout', 'displaced cutout scatter pick must use fs_pick_cutout');
  assert.equal(vertexCodeOf(cPkPln).includes('g4_eval_vertex'), false, 'plain scatter stays on plain pkScO');

  r.dispose();
  assert.deepEqual(memory(dev), { buffers: 0, textures: 0, bytes: 0 }, 'zero GPU memory leaks');
});

test('Item 5.3c: displaced skinned mesh uses displaced shadow and pick shaders on both vertex-skinned and PreSkin paths', async () => {
  for (const preSkin of [false, true]) {
    const beforeDev = devices.length;
    const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false, preSkin });
    await r.init(canvas(160, 90), { width: 160, height: 90 });
    const dev = devices[beforeDev];

    const dispSkinMat = defineMaterial((f) => {
      const puff = f.uniform('puff', 0.12);
      return {
        color: vec3(0.8, 0.6, 0.5),
        positionOffset: mul(f.normal, puff),
      };
    });

    const scene = createScene({ preset: 'outdoor', bloomStrength: 0.1, vignette: 0 });
    scene.addLight({ type: 'point', pos: [0, 4, 2], color: '#ffffff', intensity: 3, range: 16, castShadow: true });
    scene.addSkin({ id: 'hero_rig', jointCount: 2 });
    scene.add('hero_skin', makeSkinnedBox(), dispSkinMat, { pos: [0, 0.8, 0], skinIndex: 0 });

    await r.setScene(scene);
    await r.whenReady();
    r.render(CAMERA, 0.01, { force: true });
    await r.whenReady();
    if (preSkin) {
      // Allow PreSkinSystem mesh field pipeline to warm
      r.render(CAMERA, 0.015, { force: true });
      await r.whenReady();
    }

    const rec = r._world.records.byId.get('hero_skin');
    r._sunShadowInvalid = true;
    r._localShadowInvalid = true;
    log.calls.length = 0;
    log.errors.length = 0;
    r.render(CAMERA, 0.02, { force: true });
    assert.deepEqual(log.errors, [], `preSkin=${preSkin} displaced skinned render has zero fake-gpu errors`);

    const sunCalls = callsByPassLabel('sun-shadow-c0');
    const cSun = sunCalls.find((c) => drawnPickIdsFromCall(c).includes(rec.pickId));
    assert.ok(cSun, `preSkin=${preSkin} displaced skinned mesh drawn in sun shadow`);
    assert.ok(vertexCodeOf(cSun).includes('g4_eval_vertex'), `preSkin=${preSkin} displaced skinned sun shadow must evaluate g4_eval_vertex`);
    if (!preSkin) assert.ok(vertexCodeOf(cSun).includes('evSk'), 'vertex-skinned displaced sun shadow must evaluate evSk');
    assert.equal(cSun.groups[2], rec.material.uniformGroup, `preSkin=${preSkin} displaced skinned sun shadow must bind @group(2)`);

    const locCalls = callsByPassLabel('local-shadow-');
    const cLoc = locCalls.find((c) => drawnPickIdsFromCall(c).includes(rec.pickId));
    assert.ok(cLoc && vertexCodeOf(cLoc).includes('g4_eval_vertex'), `preSkin=${preSkin} displaced skinned local shadow must evaluate g4_eval_vertex`);

    // Clipped displaced skinned shadow (works on both vertex-skinned and PreSkin paths!)
    r.setClipPlanes([[0, 1, 0, -0.2]]);
    r.render(CAMERA, 0.025, { force: true });
    await r.whenReady();
    r._sunShadowInvalid = true;
    log.calls.length = 0;
    log.errors.length = 0;
    r.render(CAMERA, 0.03, { force: true });
    assert.deepEqual(log.errors, [], `preSkin=${preSkin} clipped displaced skinned render has zero errors`);
    const cClipSun = callsByPassLabel('sun-shadow-c0').find((c) => drawnPickIdsFromCall(c).includes(rec.pickId));
    assert.ok(cClipSun && vertexCodeOf(cClipSun).includes('g4_eval_vertex') && fragmentCodeOf(cClipSun).includes('evalClip'), `preSkin=${preSkin} clipped displaced skinned shadow runs g4_eval_vertex + evalClip`);
    assert.equal(cClipSun.groups[2], rec.material.uniformGroup, `preSkin=${preSkin} clipped displaced skinned shadow binds @group(2)`);
    r.setClipPlanes([]);

    log.calls.length = 0;
    log.errors.length = 0;
    await r.pickAt(80, 45);
    assert.deepEqual(log.errors, [], `preSkin=${preSkin} displaced skinned pick has zero fake-gpu errors`);
    const cPk = pickCalls(r).find((c) => drawnPickIdsFromCall(c).includes(rec.pickId));
    assert.ok(cPk, `preSkin=${preSkin} displaced skinned mesh drawn in pick pass`);
    assert.ok(vertexCodeOf(cPk).includes('g4_eval_vertex'), `preSkin=${preSkin} displaced skinned pick must evaluate g4_eval_vertex`);
    assert.equal(cPk.groups[2], rec.material.uniformGroup, `preSkin=${preSkin} displaced skinned pick must bind @group(2)`);

    r.dispose();
    assert.deepEqual(memory(dev), { buffers: 0, textures: 0, bytes: 0 }, `preSkin=${preSkin} zero GPU memory leaks`);
  }
});

test('Item 5.3d: time-varying positionOffset and live setUniform() invalidate sun & local shadow caches while static displacement still caches', async () => {
  // 1. Static displaced mesh: hits cache across steady frames, invalidates immediately on setUniform()
  {
    const beforeDev = devices.length;
    const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false });
    await r.init(canvas(160, 90), { width: 160, height: 90 });
    const dev = devices[beforeDev];

    const staticDisp = defineMaterial((f) => ({
      color: vec3(0.6, 0.5, 0.4),
      positionOffset: vec3(0, mul(sin(f.pos.x), f.uniform('amp', 0.2)), 0),
    }));
    const scene = createScene({ preset: 'outdoor', windSpeed: 0, shadowBounds: { center: [0, 0, 0], radius: 8 } });
    scene.addLight({ type: 'point', pos: [0, 4, 2], color: '#ffffff', intensity: 3, range: 16, castShadow: true });
    scene.add('static_disp', geom.sphere(0.6, 10, 8), staticDisp, { pos: [0, 0.8, 0] });

    await r.setScene(scene);
    await r.whenReady();
    // Warm up static shadow cache (latch = 1 for shadowBounds)
    r.render(CAMERA, 0.01, { force: true });
    await r.whenReady();
    r.render(CAMERA, 0.02, { force: true });

    log.calls.length = 0;
    r.render(CAMERA, 0.5, { force: true });
    assert.equal(callsByPassLabel('sun-shadow-').length, 0, 'static displaced sun shadow must hit cache when time advances');
    assert.equal(callsByPassLabel('local-shadow-').length, 0, 'static displaced local shadow must hit cache when time advances');

    // Now mutate displacement uniform via setUniform -> must invalidate sun & local shadows!
    const ok = r.setUniform('static_disp', 'amp', 0.85);
    assert.equal(ok, true, 'setUniform succeeds');
    log.calls.length = 0;
    r.render(CAMERA, 0.55, { force: true });
    assert.ok(callsByPassLabel('sun-shadow-').length > 0, 'setUniform on displaced material must re-render sun shadow');
    assert.ok(callsByPassLabel('local-shadow-').length > 0, 'setUniform on displaced material must re-render local shadow');

    r.dispose();
    assert.deepEqual(memory(dev), { buffers: 0, textures: 0, bytes: 0 }, 'static test zero GPU leaks');
  }

  // 2. Time-varying displaced mesh & scatter (windSpeed = 0): sun & local shadows re-render as time advances
  for (const kind of ['mesh', 'scatter']) {
    const beforeDev = devices.length;
    const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false });
    await r.init(canvas(160, 90), { width: 160, height: 90 });
    const dev = devices[beforeDev];

    const animDisp = defineMaterial((f) => ({
      color: vec3(0.4, 0.7, 0.3),
      positionOffset: vec3(0, mul(sin(add(f.pos.x, f.time)), 0.3), 0),
    }));
    const scene = createScene({ preset: 'outdoor', windSpeed: 0, shadowBounds: { center: [0, 0, 0], radius: 8 } });
    scene.addLight({ type: 'point', pos: [0, 4, 2], color: '#ffffff', intensity: 3, range: 16, castShadow: true });
    if (kind === 'mesh') {
      scene.add('anim_disp', geom.sphere(0.6, 10, 8), animDisp, { pos: [0, 0.8, 0] });
    } else {
      scene.add('ground', geom.bevelBox(8, 0.2, 8), { color: '#777777' }, { pos: [0, -0.1, 0] });
      const recs = packCompactScatter([{ pos: [0, 0, 0], scale: 1 }]);
      scene.addScatter('anim_plants', geom.cylinder(0.2, 1, 8), animDisp, recs, 1, { castShadow: true });
    }

    await r.setScene(scene);
    await r.whenReady();
    r.render(CAMERA, 0.01, { force: true });
    await r.whenReady();
    r.render(CAMERA, 0.02, { force: true });

    log.calls.length = 0;
    log.errors.length = 0;
    r.render(CAMERA, 1.25, { force: true });
    assert.deepEqual(log.errors, [], `anim ${kind} render zero errors`);
    assert.ok(callsByPassLabel('sun-shadow-').length > 0, `time-varying displaced ${kind} must re-render sun shadow when time advances`);
    assert.ok(callsByPassLabel('local-shadow-').length > 0, `time-varying displaced ${kind} must re-render local shadow when time advances`);

    r.dispose();
    assert.deepEqual(memory(dev), { buffers: 0, textures: 0, bytes: 0 }, `anim ${kind} zero GPU leaks`);
  }
});

test('Item 5.3e: displaced vertex external texture binds cleanly and startup lean shader stays < 9,000 chars', async () => {
  assert.ok(buildLeanDirectPbrWgsl(traitBits({ SKY: true }), false, { simpleMat: true, agxOnly: true }).length < 9000, 'cold-boot lean direct PBR shader remains < 9,000 chars');

  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  const dev = devices[beforeDev];

  const dispTexMat = defineMaterial((f) => {
    const h = f.sampleTexture(f.uv, { texture: 'dispMap', level: 0 }).x;
    return {
      color: vec3(0.5, 0.6, 0.7),
      positionOffset: vec3(0, mul(h, f.uniform('scale', 0.4)), 0),
    };
  }, { textures: { dispMap: {} } });

  const scene = createScene({ preset: 'outdoor', bloomStrength: 0.1, vignette: 0 });
  addNineLampsWithShadow(scene);
  scene.add('disp_tex', geom.sphere(0.6, 10, 8), dispTexMat, { pos: [0, 0.8, 0] });

  await r.setScene(scene);
  await r.whenReady();
  r.render(CAMERA, 0.01, { force: true });
  await r.whenReady();

  const rec = r._world.records.byId.get('disp_tex');
  r._sunShadowInvalid = true;
  r._localShadowInvalid = true;
  log.calls.length = 0;
  log.errors.length = 0;
  r.render(CAMERA, 0.02, { force: true });
  assert.deepEqual(log.errors, [], 'external-texture displaced shadow & Z-prepass zero errors');

  const cSun = callsByPassLabel('sun-shadow-c0').find((c) => drawnPickIdsFromCall(c).includes(rec.pickId));
  assert.ok(cSun && vertexCodeOf(cSun).includes('dispMap') && vertexCodeOf(cSun).includes('g4_eval_vertex'), 'sun shadow binds & samples vertex dispMap');
  assert.equal(cSun.groups[2], rec.material.uniformGroup, 'sun shadow binds @group(2) with dispMap');

  const cZ = depthPrepassCalls(r).find((c) => drawnPickIdsFromCall(c).includes(rec.pickId));
  assert.ok(cZ && vertexCodeOf(cZ).includes('dispMap') && vertexCodeOf(cZ).includes('g4_eval_vertex'), 'Z-prepass binds & samples vertex dispMap');

  log.calls.length = 0;
  log.errors.length = 0;
  await r.pickAt(80, 45);
  assert.deepEqual(log.errors, [], 'external-texture displaced pick zero errors');
  const cPk = pickCalls(r).find((c) => drawnPickIdsFromCall(c).includes(rec.pickId));
  assert.ok(cPk && vertexCodeOf(cPk).includes('dispMap') && vertexCodeOf(cPk).includes('g4_eval_vertex'), 'pick binds & samples vertex dispMap');

  // Hot-swapping external displacement texture via setMaterialTextures must update shadow/pick uniformGroup & bump shadowVersion
  const prevShVer = r._world.shadowVersion;
  const newTex = dev.createTexture({ size: [2, 2, 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  const swapped = r.setMaterialTextures('disp_tex', { dispMap: newTex.createView() });
  assert.equal(swapped, true, 'setMaterialTextures succeeds on displaced material');
  assert.ok(r._world.shadowVersion > prevShVer, 'setMaterialTextures on displaced material bumps shadowVersion');
  const newUg = rec.material.uniformGroup;
  for (const it of rec.group.items) assert.equal(it.uniforms, newUg, 'every main/shadow/pick item receives updated uniformGroup');

  // Verify shadow + Z-prepass GPURenderBundle encoding binds @group(2) cleanly on displaced meshes
  const recordedBundles = [];
  dev.createRenderBundleEncoder = (desc) => {
    const b = { label: desc?.label ?? '', draws: [], curPipe: null, groups: [] };
    recordedBundles.push(b);
    return {
      setBindGroup(i, g) { b.groups[i] = g; },
      setVertexBuffer() {},
      setIndexBuffer() {},
      setPipeline(p) { b.curPipe = p; },
      drawIndexed() { b.draws.push({ pipe: b.curPipe, groups: b.groups.slice() }); },
      finish() { return b; },
    };
  };
  r._pipes.depthOnlyBundles = true;
  r._invalidateBundles();
  r._sunShadowInvalid = true;
  log.errors.length = 0;
  r.render(CAMERA, 0.03, { force: true });
  assert.deepEqual(log.errors, [], 'displaced render bundles encode cleanly');
  const zBundle = recordedBundles.find((b) => b.draws.some((d) => d.pipe?.d?.vertex?.entryPoint === 'vs_depth_prepass'));
  assert.ok(zBundle, 'Z-prepass bundle recorded for displaced mesh');
  assert.equal(zBundle.draws[0].groups[2], rec.material.uniformGroup, 'Z-prepass bundle binds @group(2)');
  const shBundle = recordedBundles.find((b) => b.label === 'bundle-sh-0');
  if (shBundle) {
    const dispShDraw = shBundle.draws.find((d) => d.pipe?.d?.vertex?.module?.code?.includes('g4_eval_vertex'));
    assert.ok(dispShDraw && dispShDraw.groups[2] === rec.material.uniformGroup, 'shadow bundle binds @group(2)');
  }

  // Verify non-displaced defineMaterial does NOT create displaced shadow/depth/pick descriptors
  const nonDispMat = defineMaterial(() => ({ color: vec3(0.8, 0.2, 0.2) }));
  const nonDispOwn = r._pipes.field(nonDispMat.fieldGraph, 'mesh', 'non-disp', () => {});
  await nonDispOwn.ready;
  assert.equal(r._pipes.described[nonDispOwn.name('shO')], undefined, 'non-displaced defineMaterial must not create shO');
  assert.equal(r._pipes.described[nonDispOwn.name('zPreO')], undefined, 'non-displaced defineMaterial must not create zPreO');
  assert.equal(r._pipes.described[nonDispOwn.name('pk')], undefined, 'non-displaced defineMaterial must not create pk');

  // Regression: incremental add / setVisible / remove keeps r._world.triangles accurate for displaced meshes,
  // and pickAt() on a displaced mesh with look.wireframe=true stays on its displaced pick shader with 0 errors.
  const boxMesh = geom.bevelBox(0.5, 0.5, 0.5);
  const boxTris = Math.round(boxMesh.indices.length / 3);
  const trisBefore = r._world.triangles;
  r.addObject({ id: 'disp_inc_1', mesh: boxMesh, material: dispTexMat, transform: { pos: [2, 0.5, 0] } });
  r._sync();
  assert.equal(r._world.triangles, trisBefore + boxTris, 'incremental addObject (new displaced group) increments world.triangles');
  r.addObject({ id: 'disp_inc_2', mesh: boxMesh, material: dispTexMat, transform: { pos: [3.2, 0.5, 0] } });
  r._sync();
  assert.equal(r._world.triangles, trisBefore + boxTris * 2, 'incremental addObject (existing displaced group) increments world.triangles');
  r.setVisible('disp_inc_1', false);
  assert.equal(r._world.triangles, trisBefore + boxTris, 'incremental setVisible(false) decrements world.triangles');
  r.setVisible('disp_inc_1', true);
  assert.equal(r._world.triangles, trisBefore + boxTris * 2, 'incremental setVisible(true) restores world.triangles');
  r.removeObject('disp_inc_2');
  r.removeObject('disp_inc_1');
  assert.equal(r._world.triangles, trisBefore, 'incremental removeObject restores exact world.triangles');

  rec.material.look.wireframe = true;
  log.calls.length = 0;
  log.errors.length = 0;
  await r.pickAt(80, 45);
  rec.material.look.wireframe = false;
  assert.deepEqual(log.errors, [], 'pickAt() with look.wireframe=true on displaced mesh has zero errors');
  const cPkWire = pickCalls(r).find((c) => drawnPickIdsFromCall(c).includes(rec.pickId));
  assert.ok(cPkWire && vertexCodeOf(cPkWire).includes('g4_eval_vertex'), 'pickAt() with look.wireframe=true runs displaced pick shader');
  assert.equal(cPkWire.groups[2], rec.material.uniformGroup, 'pickAt() with look.wireframe=true binds @group(2)');

  r.dispose();
  newTex.destroy();
  assert.deepEqual(memory(dev), { buffers: 0, textures: 0, bytes: 0 }, 'zero GPU leaks');
});

test('Item 5.3f: live Rust Naga 31.0.1 validates every generated displaced shadow, clip-shadow, depth prepass, and pick WGSL variant', async (t) => {
  const extra = await import('../src/gpu/extra-shaders.mjs');
  const { patchCrowdSkinWgsl } = await import('../src/gpu/pipelines.mjs');
  assert.equal(typeof extra.buildDisplacedShadowWgsl, 'function', 'buildDisplacedShadowWgsl must be exported');
  assert.equal(typeof extra.buildDisplacedDepthWgsl, 'function', 'buildDisplacedDepthWgsl must be exported');
  assert.equal(typeof extra.buildDisplacedPickWgsl, 'function', 'buildDisplacedPickWgsl must be exported');

  const cases = [
    {
      label: 'local-no-uniforms',
      mat: defineMaterial((f) => ({ color: vec3(0.5, 0.5, 0.5), positionOffset: vec3(0, sin(f.pos.x), 0) })),
    },
    {
      label: 'world-uniforms-time',
      mat: defineMaterial((f) => ({
        color: f.uniform('tint', [0.8, 0.4, 0.2]),
        positionOffset: vec3(0, mul(sin(add(f.pos.x, f.time)), f.uniform('amp', 0.3)), 0),
        displacementSpace: 'world',
      })),
    },
    {
      label: 'local-ext-tex-uniforms',
      mat: defineMaterial((f) => {
        const h = f.sampleTexture(f.uv, { texture: 'heightTex', level: 0 }).x;
        return {
          color: vec3(0.4, 0.6, 0.8),
          positionOffset: vec3(0, mul(h, f.uniform('gain', 0.5)), 0),
        };
      }, { textures: { heightTex: {} } }),
    },
  ];

  const modules = [];
  for (const { label, mat } of cases) {
    const g = mat.fieldGraph;
    const fields = extra.extractFieldUniforms(g);
    const vtxSrc = extra.withLiveUniforms(g.wgslVertex || g.wgsl, fields);
    const extSpecs = extra.normalizeExtTextureSpecs(g.textures, g.texturesUsed, 16, false, false);
    const vtxExt = extSpecs.filter((x) => new RegExp(`\\b${x.wgslName}\\b`).test(vtxSrc));
    const extBindWgsl = extra.buildExternalTextureBindingsWgsl(vtxExt, /\bvar<uniform>\s*u_g4f\b/.test(vtxSrc));
    const opts = { ast: g.ast, uniforms: g.uniforms, displacementSpace: g.displacementSpace ?? g.vertexCompiled?.displacementSpace, extBindWgsl };

    for (const mode of ['mesh', 'skinned', 'scatter']) {
      modules.push({
        name: `${label}:${mode}:shadow`,
        wgsl: patchCrowdSkinWgsl(extra.buildDisplacedShadowWgsl(vtxSrc, mode, { ...opts, clip: false })),
      });
      modules.push({
        name: `${label}:${mode}:shadowClip`,
        wgsl: patchCrowdSkinWgsl(extra.buildDisplacedShadowWgsl(vtxSrc, mode, { ...opts, clip: true })),
      });
      modules.push({
        name: `${label}:${mode}:pick`,
        wgsl: patchCrowdSkinWgsl(extra.buildDisplacedPickWgsl(vtxSrc, mode, opts)),
      });
    }
    modules.push({
      name: `${label}:mesh:depth`,
      wgsl: extra.buildDisplacedDepthWgsl(vtxSrc, { ...opts, clip: false }),
    });
    modules.push({
      name: `${label}:mesh:depthClip`,
      wgsl: extra.buildDisplacedDepthWgsl(vtxSrc, { ...opts, clip: true }),
    });
  }

  for (const m of modules) {
    assertWebGpu10Limits(m.name, m.wgsl);
    assert.ok(m.wgsl.includes('g4_eval_vertex'), `${m.name} must invoke g4_eval_vertex`);
  }

  if (!BRIDGE_LOADER) {
    t.skip('gelatin-three-bridge Naga validator not present in this environment');
    return;
  }
  const { loadGlslBridge } = await import(pathToFileURL(BRIDGE_LOADER).href);
  const bridge = await loadGlslBridge();
  for (const m of modules) {
    const res = bridge.validateWgsl(m.wgsl);
    assert.equal(res.ok, true, `Naga 31.0.1 failed on ${m.name}: ${JSON.stringify(res.errors ?? res.error ?? res)}`);
    assert.ok(Array.isArray(res.entryPoints) && res.entryPoints.length >= 1, `${m.name} must expose at least one entry point`);
  }
});
