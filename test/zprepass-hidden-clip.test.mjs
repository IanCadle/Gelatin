// Stage 1 Item 1.6 (Fixes F10):
// The opaque Z-prepass (both ordinary hdr-frame.mjs and large-scene cull-instances.mjs) must:
//   - skip objects hidden by layerMask or mirror excludeIds,
//   - skip objects with depthWrite: false or depthTest: false,
//   - draw clipped objects (material or global clipPlanes) with a clip-aware depth shader (evalClip + discard),
//   - cache r._bundles.zPre per layerMask & clip state so mirrors/secondary cameras never replay the main camera's list.
import test from 'node:test';
import assert from 'node:assert/strict';
import { canvas, devices, install, log, memory } from './helpers/fake-gpu.mjs';
import { createScene, geom } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import { InstanceCuller } from '../src/gpu/cull-instances.mjs';

install();

const CAMERA = { eye: [0, 2, 8], target: [0, 0.5, 0] };

function addNineLamps(scene) {
  for (let i = 0; i < 9; i++) {
    scene.addLight({
      type: 'point',
      pos: [(i - 4) * 1.5, 3, 1],
      color: '#ffffff',
      intensity: 2,
      range: 12,
    });
  }
}

function depthPrepassCalls(r) {
  return log.calls.filter((c) => (c.pass?.colorAttachments?.length ?? 0) === 0 && c.pass?.depthStencilAttachment?.view === r._rt.dv);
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

test('Item 1.6: 9-lamp Z-prepass skips hidden layerMask, depthWrite:false, depthTest:false, mirror excludeIds, and clips clipped objects', async () => {
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  const dev = devices[beforeDev];

  const scene = createScene({ preset: 'studio', bloomStrength: 0.2, vignette: 0 });
  addNineLamps(scene);
  scene.add('vis_solid', geom.bevelBox(1, 1, 1), { color: '#cccccc' }, { pos: [-2, 0.5, 0], layerMask: 1 });
  scene.add('hidden_layer2', geom.sphere(0.6, 12, 8), { color: '#ff4444' }, { pos: [0, 0.5, 0], layerMask: 2 });
  scene.add('no_depth_write', geom.cylinder(0.4, 1, 12), { color: '#44ff44', depthWrite: false }, { pos: [2, 0.5, 0], layerMask: 1 });
  scene.add('no_depth_test', geom.bevelBox(0.7, 0.7, 0.7), { color: '#4444ff', depthTest: false }, { pos: [4, 0.5, 0], layerMask: 1 });
  scene.add('clipped_solid', geom.torus(0.5, 0.18, 12, 8), { color: '#ffaa22', clipPlanes: [[0, 1, 0, -0.5]] }, { pos: [-4, 0.5, 0], layerMask: 1 });

  await r.setScene(scene);
  await r.whenReady();
  // Warm Z-prepass pipelines across one frame
  r.render(CAMERA, 0.01, { force: true });
  await r.whenReady();

  const pickOf = (id) => r._world.records.byId.get(id).pickId;
  const visPid = pickOf('vis_solid');
  const hidPid = pickOf('hidden_layer2');
  const noDwPid = pickOf('no_depth_write');
  const noDtPid = pickOf('no_depth_test');
  const clipPid = pickOf('clipped_solid');

  // 1. Main camera (layerMask = 1)
  log.calls.length = 0;
  log.errors.length = 0;
  r.render(CAMERA, 0.02, { force: true });
  assert.deepEqual(log.errors, [], 'main render zero fake-gpu errors');

  const zCalls = depthPrepassCalls(r);
  assert.ok(zCalls.length > 0, '9 lamps must run opaque Z-prepass');
  const drawnByPid = new Map();
  for (const c of zCalls) {
    for (const pid of drawnPickIdsFromCall(c)) drawnByPid.set(pid, c.pipeline);
  }
  assert.ok(drawnByPid.has(visPid), 'visible opaque solid must be drawn in Z-prepass');
  assert.equal(drawnByPid.has(hidPid), false, 'layerMask=2 object must be skipped in layerMask=1 Z-prepass');
  assert.equal(drawnByPid.has(noDwPid), false, 'depthWrite:false object must be skipped in Z-prepass');
  assert.equal(drawnByPid.has(noDtPid), false, 'depthTest:false object must be skipped in Z-prepass');
  assert.ok(drawnByPid.has(clipPid), 'clipped solid must be drawn in Z-prepass');

  const clipPipe = drawnByPid.get(clipPid);
  assert.ok(clipPipe?.d?.fragment?.entryPoint?.includes('clip'), `clipped object must use a clip fragment depth shader, got fragment=${clipPipe?.d?.fragment?.entryPoint}`);
  assert.ok(clipPipe?.d?.fragment?.module?.code?.includes('evalClip'), 'clip depth shader must call evalClip()');
  assert.ok(clipPipe?.d?.fragment?.module?.code?.includes('discard'), 'clip depth shader must discard clipped fragments');

  // 2. Layer-2 camera sees hidden_layer2 and skips layer-1 objects
  log.calls.length = 0;
  r.render({ ...CAMERA, layerMask: 2 }, 0.03, { force: true });
  const zCallsL2 = depthPrepassCalls(r);
  const pidsL2 = new Set(zCallsL2.flatMap(drawnPickIdsFromCall));
  assert.equal(pidsL2.has(hidPid), true, 'layerMask=2 camera must include layer-2 object in Z-prepass');
  assert.equal(pidsL2.has(visPid), false, 'layerMask=2 camera must skip layer-1 objects in Z-prepass');

  // 3. Mirror / RTT excludeIds skips excluded object in Z-prepass (even if cached bundle exists)
  log.calls.length = 0;
  const rttTex = r.renderToTexture(CAMERA, 0.035, { width: 160, height: 90, excludeIds: ['vis_solid'] });
  const zCallsEx = depthPrepassCalls(r);
  const pidsEx = new Set(zCallsEx.flatMap(drawnPickIdsFromCall));
  assert.equal(pidsEx.has(visPid), false, 'mirror excludeIds object must be skipped in Z-prepass');
  assert.equal(pidsEx.has(clipPid), true, 'non-excluded clipped object still drawn in mirror Z-prepass');
  rttTex?.destroy?.();

  // 4. Global setClipPlanes() switches ALL Z-prepass draws to clip-aware depth shader
  r.setClipPlanes([[1, 0, 0, 0]]);
  r.render(CAMERA, 0.04, { force: true });
  await r.whenReady();
  log.calls.length = 0;
  r.render(CAMERA, 0.05, { force: true });
  const zCallsGlobalClip = depthPrepassCalls(r);
  assert.ok(zCallsGlobalClip.length > 0, 'global clip Z-prepass draws');
  for (const c of zCallsGlobalClip) {
    assert.ok(c.pipeline?.d?.fragment?.entryPoint?.includes('clip'), `global clipPlanes must draw every Z-prepass object with clip shader, got ${c.pipeline?.d?.fragment?.entryPoint}`);
  }

  r.dispose();
  assert.deepEqual(memory(dev), { buffers: 0, textures: 0, bytes: 0 }, 'zero GPU leaks');
});

test('Item 1.6: r._bundles.zPre is cached per layerMask & clip state so mirrors never replay the main camera bundle', async () => {
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  const dev = devices[beforeDev];

  const recordedBundles = [];
  const executedBundles = [];
  dev.createRenderBundleEncoder = () => {
    const rec = { id: recordedBundles.length + 1, draws: [], curPipe: null, finished: false };
    recordedBundles.push(rec);
    return {
      setBindGroup() {},
      setVertexBuffer() {},
      setIndexBuffer() {},
      setPipeline(p) { rec.curPipe = p; },
      drawIndexed(count, instances, firstIndex, baseVertex, firstInstance) {
        rec.draws.push({ firstInstance, instances, frag: rec.curPipe?.d?.fragment?.entryPoint ?? null });
      },
      finish() { rec.finished = true; return rec; },
    };
  };
  const origEnc = dev.createCommandEncoder.bind(dev);
  dev.createCommandEncoder = () => {
    const enc = origEnc();
    const origBrp = enc.beginRenderPass.bind(enc);
    enc.beginRenderPass = (desc) => {
      const isZPre = (desc.colorAttachments?.length ?? 0) === 0 && desc.depthStencilAttachment?.view === r._rt.dv;
      const p = origBrp(desc);
      if (!isZPre) return p;
      return new Proxy(p, {
        get(t, k) {
          if (k === 'executeBundles') return (bs) => { for (const b of bs) executedBundles.push(b); return t.executeBundles?.(bs); };
          return t[k];
        },
      });
    };
    return enc;
  };

  const scene = createScene({ preset: 'studio', bloomStrength: 0.2, vignette: 0 });
  addNineLamps(scene);
  scene.add('l1_box', geom.bevelBox(1, 1, 1), { color: '#ccc' }, { pos: [-1, 0.5, 0], layerMask: 1 });
  scene.add('l2_sphere', geom.sphere(0.6, 12, 8), { color: '#c44' }, { pos: [1, 0.5, 0], layerMask: 2 });
  await r.setScene(scene);
  await r.whenReady();
  r.render(CAMERA, 0.01, { force: true });
  await r.whenReady();

  recordedBundles.length = 0;
  executedBundles.length = 0;

  // Frame A: main camera (layerMask = 1) records bundle for layer 1
  r.render(CAMERA, 0.02, { force: true });
  const zPreExec1 = executedBundles.at(-1);
  assert.ok(zPreExec1, 'layer 1 Z-prepass executed a bundle');
  assert.equal(zPreExec1.draws.length, 1, 'layer 1 Z-prepass bundle has only layer-1 object');

  // Frame B: mirror / secondary camera (layerMask = 2) must record a SEPARATE bundle, NOT replay layer 1's bundle!
  r.render({ ...CAMERA, layerMask: 2 }, 0.03, { force: true });
  const zPreExec2 = executedBundles.at(-1);
  assert.ok(zPreExec2, 'layer 2 Z-prepass executed a bundle');
  assert.notEqual(zPreExec2, zPreExec1, 'layerMask=2 camera must NOT replay layerMask=1 Z-prepass bundle');
  assert.equal(zPreExec2.draws.length, 1, 'layer 2 Z-prepass bundle has only layer-2 object');

  // Frame C: back to layerMask = 1 reuses the cached layer-1 bundle without re-recording
  const countBeforeReuse = recordedBundles.length;
  r.render(CAMERA, 0.04, { force: true });
  assert.equal(executedBundles.at(-1), zPreExec1, 'layerMask=1 reuses its cached Z-prepass bundle');
  assert.equal(recordedBundles.length, countBeforeReuse, 'no extra bundle recorded on cache hit');

  // Frame D: enabling global setClipPlanes() must NOT replay the unclipped bundle!
  r.setClipPlanes([[0, 1, 0, -0.5]]);
  r.render(CAMERA, 0.05, { force: true });
  await r.whenReady();
  executedBundles.length = 0;
  r.render(CAMERA, 0.06, { force: true });
  const zPreExecClip = executedBundles.at(-1);
  assert.ok(zPreExecClip, 'clipped Z-prepass executed a bundle');
  assert.notEqual(zPreExecClip, zPreExec1, 'clipped Z-prepass must NOT replay unclipped bundle');
  assert.ok(zPreExecClip.draws.every((d) => d.frag?.includes('clip')), `clipped bundle must use clip fragment shader, got: ${JSON.stringify(zPreExecClip.draws)}`);

  r.dispose();
  assert.deepEqual(memory(dev), { buffers: 0, textures: 0, bytes: 0 }, 'zero GPU leaks');
});

test('Item 1.6: InstanceCuller.drawDepthPrepass skips hidden layerMask, depthWrite:false, depthTest:false, and uses clip depth pipeline for clipped batches', async () => {
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  const dev = devices[beforeDev];

  const scene = createScene({ preset: 'studio', bloomStrength: 0.2, vignette: 0 });
  scene.add('vis_solid', geom.bevelBox(1, 1, 1), { color: '#ccc' }, { pos: [-2, 0.5, 0], layerMask: 1 });
  scene.add('hidden_layer2', geom.sphere(0.6, 12, 8), { color: '#f44' }, { pos: [0, 0.5, 0], layerMask: 2 });
  scene.add('no_depth_write', geom.cylinder(0.4, 1, 12), { color: '#4f4', depthWrite: false }, { pos: [2, 0.5, 0], layerMask: 1 });
  scene.add('no_depth_test', geom.bevelBox(0.7, 0.7, 0.7), { color: '#44f', depthTest: false }, { pos: [4, 0.5, 0], layerMask: 1 });
  scene.add('clipped_solid', geom.torus(0.5, 0.18, 12, 8), { color: '#fa2', clipPlanes: [[0, 1, 0, -0.5]] }, { pos: [-4, 0.5, 0], layerMask: 1 });
  await r.setScene(scene);
  await r.whenReady();

  const culler = new InstanceCuller(dev, r._pipes.layouts.mainScene, r._pipes.layouts.sc, 1, r.swapFormat);
  culler.syncBatches(r._world.lists.main, r._world.instances.buffer);

  // Warm both normal and clip depth pipelines
  culler.getDepthPipeline('pO', false);
  culler.getDepthPipeline('pO', true);
  await Promise.all([...culler._pendingDepth.values()]);

  // 1. layerMask = 1, no global clip -> draws vis_solid (unclipped) + clipped_solid (clipped), skips layer2 + depthWrite:false + depthTest:false
  log.calls.length = 0;
  log.errors.length = 0;
  const enc1 = dev.createCommandEncoder();
  const zc1 = culler.drawDepthPrepass(enc1, r._rt.dv, r._world, r._bg.mainScene, { layerMask: 1, hasGlobalClip: false });
  dev.queue.submit([enc1.finish()]);
  assert.deepEqual(log.errors, [], 'culler drawDepthPrepass zero errors');
  assert.equal(zc1, 2, `expected exactly 2 culled Z-prepass batches (vis_solid + clipped_solid), got ${zc1}`);

  const cullCalls1 = log.calls.filter((c) => c.pass?.label === 'cull-z-prepass');
  const drawnBatchIndices1 = cullCalls1.map((c) => Math.round((c.args[1] ?? 0) / 20));
  const drawnIds1 = drawnBatchIndices1.map((bi) => culler.batches[bi]?.item?.r?.id);
  assert.ok(drawnIds1.includes('vis_solid'), `vis_solid must be drawn (got ${drawnIds1})`);
  assert.ok(drawnIds1.includes('clipped_solid'), `clipped_solid must be drawn (got ${drawnIds1})`);
  assert.equal(drawnIds1.includes('hidden_layer2'), false, 'hidden_layer2 must be skipped');
  assert.equal(drawnIds1.includes('no_depth_write'), false, 'no_depth_write must be skipped');
  assert.equal(drawnIds1.includes('no_depth_test'), false, 'no_depth_test must be skipped');

  const clipCall = cullCalls1[drawnIds1.indexOf('clipped_solid')];
  assert.ok(clipCall?.pipeline?.d?.fragment?.entryPoint?.includes('clip'), `culled clipped batch must use clip fragment shader, got ${clipCall?.pipeline?.d?.fragment?.entryPoint}`);
  assert.ok(clipCall?.pipeline?.d?.fragment?.module?.code?.includes('evalClip'), 'culled clip depth shader must call evalClip');
  assert.ok(clipCall?.pipeline?.d?.fragment?.module?.code?.includes('discard'), 'culled clip depth shader must discard');

  // 2. exclude set skips excluded batch in culled Z-prepass
  log.calls.length = 0;
  const encEx = dev.createCommandEncoder();
  const zcEx = culler.drawDepthPrepass(encEx, r._rt.dv, r._world, r._bg.mainScene, { layerMask: 1, hasGlobalClip: false, exclude: new Set(['vis_solid']) });
  dev.queue.submit([encEx.finish()]);
  assert.equal(zcEx, 1, 'exclude set skips vis_solid in culled Z-prepass');

  // 3. hasGlobalClip = true -> vis_solid also uses clip depth shader
  log.calls.length = 0;
  const enc2 = dev.createCommandEncoder();
  const zc2 = culler.drawDepthPrepass(enc2, r._rt.dv, r._world, r._bg.mainScene, { layerMask: 1, hasGlobalClip: true });
  dev.queue.submit([enc2.finish()]);
  assert.equal(zc2, 2);
  const cullCalls2 = log.calls.filter((c) => c.pass?.label === 'cull-z-prepass');
  for (const c of cullCalls2) {
    assert.ok(c.pipeline?.d?.fragment?.entryPoint?.includes('clip'), `global clip must use clip depth shader for every culled batch, got ${c.pipeline?.d?.fragment?.entryPoint}`);
  }

  culler.destroy();
  r.dispose();
  assert.deepEqual(memory(dev), { buffers: 0, textures: 0, bytes: 0 }, 'zero GPU leaks');
});
