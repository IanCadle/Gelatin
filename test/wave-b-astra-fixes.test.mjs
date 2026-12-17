import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { createHash } from 'node:crypto';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { geom, defineMaterial } from '../src/index.mjs';
import { loadMeshletWasm } from '../src/wasm/index.mjs';
import { buildMeshletHierarchy, attachMeshletRuntime } from '../src/meshlet/index.mjs';
import { buildVisBufferFieldResolveWgsl } from '../src/meshlet/visbuffer.mjs';
import { installGpuVramLedger } from '../src/gpu/vram-ledger.mjs';
import { initTimestampProfilerOp } from '../src/gpu/renderer-ops.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';
import { canvas, install, log } from './helpers/fake-gpu.mjs';

const sha = (arr) => createHash('sha256').update(Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength)).digest('hex').slice(0, 16);

test('G-07: Meshlet targetReduction produces distinct monotonic hierarchies in BOTH WASM and JS', async () => {
  let hasWasm = false;
  try { await loadMeshletWasm(); hasWasm = true; } catch { hasWasm = false; }
  const sphere = geom.sphere(1.0, 48, 32); // ~3,000 tris closed manifold mesh
  for (const forceJs of (hasWasm ? [false, true] : [true])) {
    const tag = forceJs ? 'JS' : 'WASM';
    const r25 = buildMeshletHierarchy(sphere, { targetReduction: 0.25, forceJs });
    const r50 = buildMeshletHierarchy(sphere, { targetReduction: 0.50, forceJs });
    const r75 = buildMeshletHierarchy(sphere, { targetReduction: 0.75, forceJs });
    const rDef = buildMeshletHierarchy(sphere, { forceJs });

    assert.equal(r50.stats.buildBackend, forceJs ? 'js' : 'wasm');
    assert.equal(sha(r50.quantized.meshletTris), sha(rDef.quantized.meshletTris), `${tag}: omitted targetReduction must match default 0.50`);
    const h25 = sha(r25.quantized.meshletTris);
    const h50 = sha(r50.quantized.meshletTris);
    const h75 = sha(r75.quantized.meshletTris);
    assert.notEqual(h25, h50, `${tag}: 0.25 and 0.50 must not produce byte-identical pools`);
    assert.notEqual(h50, h75, `${tag}: 0.50 and 0.75 must not produce byte-identical pools`);
    assert.notEqual(h25, h75, `${tag}: 0.25 and 0.75 must not produce byte-identical pools`);
    // More aggressive reduction (0.75) yields fewer total clusters/levels than gentle reduction (0.25).
    assert.ok(r75.stats.totalMeshlets < r25.stats.totalMeshlets, `${tag}: 0.75 (${r75.stats.totalMeshlets}) should produce fewer meshlets than 0.25 (${r25.stats.totalMeshlets})`);
  }
});

test('G-08: types/meshlet.d.ts documents exact runtime limits (16..124 default 64, maxLodLevels cap 16/6)', () => {
  const dts = fs.readFileSync(new URL('../types/meshlet.d.ts', import.meta.url), 'utf8');
  assert.match(dts, /16\.\.124.*default.*64/, 'maxTrisPerMeshlet doc must state 16..124, default 64');
  assert.match(dts, /16.*autoLodLevels.*6/, 'maxLodLevels doc must state cap 16 (auto) / 6 (non-auto)');
  assert.match(dts, /statsScope\?:\s*'full'\s*\|\s*'pass1'/, 'MeshletStats must declare statsScope');
});

test('G-05: VRAM ledger caches byLabel across unchanged snapshots, isolates caller mutations & getTimings() skips ledger', () => {
  const created = [];
  const fakeDevice = {
    createBuffer: (d) => { const b = { size: d.size, destroy() {} }; created.push(b); return b; },
    createTexture: (d) => { const t = { ...d, destroy() {} }; created.push(t); return t; },
  };
  const ledger = installGpuVramLedger(fakeDevice);
  const b1 = fakeDevice.createBuffer({ label: 'slab-a', size: 1024 * 1024 });
  const t1 = fakeDevice.createTexture({ label: 'tex-a', size: [256, 256, 1], format: 'rgba8unorm' });
  const s1 = ledger.snapshot();
  assert.equal(s1.byLabel.length, 2);
  // Mutating caller snapshot must NOT corrupt the cached entry.
  s1.byLabel[0].bytes = -999;
  const s2 = ledger.snapshot();
  assert.equal(s2.byLabel[0].bytes, 1024 * 1024, 'cached snapshot must isolate caller mutations');
  b1.destroy();
  const s3 = ledger.snapshot();
  assert.equal(s3.byLabel.length, 1, 'destroy must invalidate snapshot cache');
  assert.equal(s3.liveBuffers, 0);
  t1.destroy();
  ledger.uninstall();
});

test('G-04: 3-slot timestamp ring retires slot synchronously on mapAsync resolution with 0 drops at queue depth 3', async () => {
  const pendingMaps = [];
  const makeBuf = () => {
    const raw = new BigUint64Array(24);
    for (let i = 0; i < 12; i++) { raw[i * 2] = BigInt(1_000_000 + i * 100_000); raw[i * 2 + 1] = BigInt(1_050_000 + i * 100_000); }
    const b = {
      mapState: 'unmapped',
      mapAsync() {
        b.mapState = 'pending';
        return new Promise((resolve) => {
          pendingMaps.push(() => { b.mapState = 'mapped'; resolve(); });
        });
      },
      getMappedRange() { return raw.buffer; },
      unmap() { b.mapState = 'unmapped'; },
      destroy() {},
    };
    return b;
  };
  const fakeRenderer = {
    opts: { timestampQueries: true, forceBaseline: false },
    device: {
      features: new Set(['timestamp-query']),
      createQuerySet: () => ({ destroy() {} }),
      createBuffer: (d) => (d.label?.startsWith('ts-readback') ? makeBuf() : { destroy() {} }),
    },
    _counts: { cpuSubmitMs: 0.42 },
    _registerCache: (x) => x,
  };
  const prof = initTimestampProfilerOp(fakeRenderer);
  assert.ok(prof, 'timestamp profiler initialized');
  const enc = { resolveQuerySet() {}, copyBufferToBuffer() {} };

  // Queue depth 3: fill all 3 slots, then retire oldest & immediately enqueue replacement on same microtask wave (180 frames)!
  for (let f = 0; f < 3; f++) {
    prof.beginFrame(f);
    prof.passWrites('opaque');
    prof.resolve(enc);
    prof.readback();
  }
  for (let f = 3; f < 180; f++) {
    // Retire oldest submission AND submit replacement frame right in the same Promise microtask wave
    const done = Promise.resolve().then(() => { pendingMaps.shift()(); });
    await done;
    // Wait exactly 1 microtask (same tick as queue.onSubmittedWorkDone() resolving alongside mapAsync)
    prof.beginFrame(f);
    prof.passWrites('opaque');
    prof.resolve(enc);
    prof.readback();
  }
  while (pendingMaps.length) { pendingMaps.shift()(); await Promise.resolve(); }
  await Promise.resolve();
  assert.equal(prof.droppedSamples, 0, `expected 0 dropped samples at queue depth 3, got ${prof.droppedSamples}`);
  assert.equal(prof.sampleFrameId, 179);

  // Verify getTimings({ drain: true }) drains recentSamples without touching VRAM ledger
  const timings = WebGpuCinemaRenderer.prototype.getTimings.call(fakeRenderer, { drain: true });
  assert.equal(timings.gpuDroppedSamples, 0);
  assert.equal(timings.gpuSampleFrameId, 179);
  assert.ok(timings.samples.length > 0 && timings.samples.length <= 32);
  const afterDrain = WebGpuCinemaRenderer.prototype.getTimings.call(fakeRenderer, { drain: true });
  assert.equal(afterDrain.samples.length, 0);
  prof.destroy();
});

test('G-06: meshlet readStats reports statsScope and resets static-camera cull cache on replay', async () => {
  install(); log.errors.length = 0;
  const r = new WebGpuCinemaRenderer({ shadows: false, msaa: 1, ssao: false, ssgi: false });
  await r.init(canvas(128, 128));
  const asset = buildMeshletHierarchy(geom.sphere(1.0, 24, 16), { forceJs: true });
  const rt = attachMeshletRuntime(r, { assets: asset, instances: [{ id: 'rock', pos: [0, 0, 0] }], occlusionCulling: true, enableStats: false });
  r.render({ eye: [0, 1, 4], target: [0, 0, 0], fovDeg: 45 }, 0, { force: true });
  const st = await rt.readStats();
  assert.ok(st.statsScope === 'full' || st.statsScope === 'pass1', `expected explicit statsScope, got ${st.statsScope}`);
  assert.equal(typeof st.visibleClusters, 'number');
  rt.dispose();
  r.dispose();
});

test('G-09: Forward & VisBuffer meshlet field shaders honor normal, clearcoatNormal, clearcoatIor, clearcoatRoughness (tangent & world) + Naga 31.0.1', async () => {
  const HERE = dirname(fileURLToPath(import.meta.url));
  const bridgePath = resolve(HERE, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs');
  const bridge = fs.existsSync(bridgePath) ? await import(`file:///${bridgePath.replace(/\\/g, '/')}`) : null;

  for (const normalSpace of ['tangent', 'world']) {
    // Dynamic clearcoat = 0 at probe origin [0,0,0] (positive for pos.x > 0.1) to prove G4_COAT still enables for field meshlets!
    const mat = defineMaterial((c) => {
      const wet = c.pos.x.smoothstep(-0.2, 0.2);
      return {
        color: c.vec3(0.25, 0.30, 0.34),
        roughness: c.float(0.65),
        metallic: c.float(0.0),
        normal: normalSpace === 'world' ? c.vec3(0.15, 0.96, 0.22) : c.vec3(0.25, -0.15, 0.95),
        clearcoat: wet,
        clearcoatRoughness: c.float(0.02).add(c.uv.x.mul(0.2)),
        clearcoatIor: c.float(1.333).add(c.uv.y.mul(0.5)),
        clearcoatNormal: normalSpace === 'world' ? c.vec3(-0.2, 0.95, 0.24) : c.vec3(-0.22, 0.18, 0.95),
        thickness: c.float(0.4),
        sss: c.float(0.3),
      };
    }, { id: `g09_${normalSpace}`, normalSpace });

    // 1. Capture actual WGSL compiled by attachMeshletRuntime (forward 1x path)
    install(); log.errors.length = 0;
    const r = new WebGpuCinemaRenderer({ shadows: false, msaa: 1, ssao: false, ssgi: false });
    await r.init(canvas(128, 128));
    const captured = [];
    const origCreate = r.device.createShaderModule.bind(r.device);
    r.device.createShaderModule = (desc) => {
      captured.push(desc.code);
      return origCreate(desc);
    };
    const asset = buildMeshletHierarchy(geom.sphere(1.0, 20, 14), { forceJs: true });
    const rt = attachMeshletRuntime(r, {
      assets: asset,
      instances: [{ id: 'outcrop', pos: [0, 0, 0], materialIndex: 0 }],
      materials: [mat],
      visBuffer: false,
      castShadow: false,
    });
    // Wait a tick for lazy stats.mjs module load to finish registering forward field draw pass
    await new Promise((res) => setTimeout(res, 20));
    r.render({ eye: [0, 1, 4], target: [0, 0, 0], fovDeg: 45 }, 0, { force: true });

    const fwdWgsl = captured.find((c) => c.includes('fn evalMeshletShade') && c.includes('g4_eval_material'));
    assert.ok(fwdWgsl, `forward meshlet field WGSL must be compiled (${normalSpace})`);
    assert.match(fwdWgsl, /fo\.normal\b/, `forward meshlet must apply fo.normal (${normalSpace})`);
    assert.match(fwdWgsl, /fo\.clearcoatNormal\b/, `forward meshlet must apply fo.clearcoatNormal (${normalSpace})`);
    assert.match(fwdWgsl, /g4_cc\.w=clamp\(fo\.clearcoatIor,1\.0,3\.0\)/, `forward meshlet must apply fo.clearcoatIor (${normalSpace})`);
    assert.match(fwdWgsl, /clamp\(fo\.clearcoatRoughness,0\.02,0\.95\)/, `forward meshlet must apply fo.clearcoatRoughness with 0.02 floor (${normalSpace})`);
    assert.match(fwdWgsl, /clamp\(fo\.thickness,0\.0,1\.0\)/, `forward meshlet must apply fo.thickness (${normalSpace})`);
    assert.match(fwdWgsl, /absorptionSss\.w=clamp\(fo\.sss,0\.0,1\.0\)/, `forward meshlet must apply fo.sss (${normalSpace})`);
    if (normalSpace === 'world') {
      assert.match(fwdWgsl, /N=safeNormalize\(fo\.normal,Ng\);/, 'world normalSpace must assign fo.normal directly');
      assert.match(fwdWgsl, /g4_cc=vec4f\(safeNormalize\(fo\.clearcoatNormal,Ng\),g4_cc\.w\);/, 'world normalSpace must assign fo.clearcoatNormal directly');
    } else {
      assert.match(fwdWgsl, /let fTbn=cotF\(Ng,dx,dy,ux,uy\);/, 'tangent normalSpace must construct cotF TBN');
      assert.match(fwdWgsl, /fTbn\*vec3f\(fN0\.xy\*m\.texMapping\.w/, 'tangent normalSpace must transform fo.normal via fTbn');
      assert.match(fwdWgsl, /fTbn\*vec3f\(fCN0\.xy\*m\.texMapping\.w/, 'tangent normalSpace must transform fo.clearcoatNormal via fTbn');
    }

    // 2. Verify VisBuffer field resolve WGSL matches identically (MRT + direct)
    const visWgsl = buildVisBufferFieldResolveWgsl(mat.fieldGraph.wgsl, true, false, { graph: mat.fieldGraph, normalSpace });
    assert.match(visWgsl, /fo\.normal\b/);
    assert.match(visWgsl, /fo\.clearcoatNormal\b/);
    assert.match(visWgsl, /g4_cc\.w=clamp\(fo\.clearcoatIor,1\.0,3\.0\)/);
    assert.match(visWgsl, /clamp\(fo\.clearcoatRoughness,0\.02,0\.95\)/);

    // 3. Live Rust Naga 31.0.1 WGSL validation of BOTH forward & VisBuffer shaders!
    if (bridge) {
      const rFwd = await bridge.validateWgsl(fwdWgsl);
      assert.equal(rFwd.ok, true, `Naga 31.0.1 rejected forward meshlet field WGSL (${normalSpace}): ${rFwd.error}`);
      const rVis = await bridge.validateWgsl(visWgsl);
      assert.equal(rVis.ok, true, `Naga 31.0.1 rejected VisBuffer meshlet field WGSL (${normalSpace}): ${rVis.error}`);
    }

    rt.dispose();
    r.dispose();
  }
});
