// Gelatin v1.7.2 Zero-Defect Pass — Lane 4 regression tests (#34-#38, #82-#89, #94-#96).
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

import { createScene, encodePNG, geom, mat4, mountViewer } from '../src/index.mjs';
import {
  createPhysicsWorld,
  createSpatialWorld,
  drapeCloth,
  dropToRest,
} from '../src/sim/index.mjs';
import { createAnimationClip, createAnimationMixer, createSkeleton } from '../src/anim/index.mjs';
import { createAnimationStateMachine } from '../src/anim/state-machine.mjs';
import { createTransformGizmo } from '../src/viewer/transform-gizmo.mjs';
import { RuntimeSdfAtlas } from '../src/viewer/msdf-text.mjs';
import { SoftwareRenderer } from '../src/viewer/software.mjs';
import { WebGl2FallbackRenderer } from '../src/viewer/webgl2.mjs';
import { handleMcpRequest, MCP_TOOLS } from '../src/agent/mcp.mjs';
import { acquireGpuLock } from '../scripts/chrome.mjs';
import { install as installFakeGpu, canvas as makeGpuCanvas } from './helpers/fake-gpu.mjs';
import { webgl2Canvas } from './helpers/fake-webgl2.mjs';

if (typeof globalThis.ImageData === 'undefined') {
  globalThis.ImageData = class { constructor(data, width, height) { Object.assign(this, { data, width, height }); } };
}

function makeSoftwareCanvas(w = 96, h = 64) {
  let lastImg = null;
  return {
    width: w, height: h, tagName: 'CANVAS', clientWidth: w, clientHeight: h, style: {},
    get lastImage() { return lastImg; },
    getBoundingClientRect() { return { left: 0, top: 0, width: this.clientWidth, height: this.clientHeight }; },
    addEventListener() {}, removeEventListener() {}, setAttribute() {}, remove() {},
    getContext(kind) {
      if (kind !== '2d') return null;
      return {
        createImageData: (cw, ch) => ({ width: cw, height: ch, data: new Uint8ClampedArray(cw * ch * 4) }),
        putImageData(img) { lastImg = img; },
        drawImage() {},
        getImageData: (_x, _y, cw, ch) => ({ data: lastImg?.data ?? new Uint8ClampedArray(cw * ch * 4) }),
      };
    },
  };
}

function callMcp(name, args = {}, opts = {}) {
  return handleMcpRequest({ jsonrpc: '2.0', id: 1, method: 'tools/call', params: { name, arguments: args } }, opts);
}

function closeTo(a, b, eps = 1e-3, msg = '') {
  assert.ok(Math.abs(a - b) <= eps, `${msg}: expected ${a} within ${eps} of ${b} (diff=${Math.abs(a - b)})`);
}

async function loadRapierIfAvailable() {
  try {
    const mod = await import('@dimforge/rapier3d-compat');
    const RAPIER = mod.default ?? mod;
    await RAPIER.init();
    return RAPIER;
  } catch {
    return null;
  }
}

// ---------------------------------------------------------------------------
// #34 — gelatin_check_walkability supports [x, z] points & aligns schema minimums
// ---------------------------------------------------------------------------
test('#34: gelatin_check_walkability accepts [x, z] points/waypoints and aligns schema minimums', async () => {
  const floor = createScene('studio');
  floor.add('floor', geom.bevelBox(20, 0.4, 20, 0.02, 1), { id: 'f', color: '#888888' }, { pos: [0, -0.2, 0] });

  const res = await callMcp('gelatin_check_walkability', {
    scene: floor,
    from: [0, 0],
    to: [3, 2],
    waypoints: [[0, 0], [1.5, 1], [3, 2]],
  });
  assert.equal(res.error, undefined, JSON.stringify(res));
  assert.equal(res.result.isError, false);
  assert.equal(res.result.structuredContent.ok, true);
  assert.equal(res.result.structuredContent.reached, true);

  // Schema minimums align with verifyWalkability (radius >= 0.05, maxSlopeDeg >= 1, speed >= 0.05)
  for (const badArgs of [
    { scene: floor, from: [0, 0], to: [1, 0], capsule: { radius: 0.01 } },
    { scene: floor, from: [0, 0], to: [1, 0], capsule: { maxSlopeDeg: 0 } },
    { scene: floor, from: [0, 0], to: [1, 0], speed: 0.01 },
  ]) {
    const bad = await callMcp('gelatin_check_walkability', badArgs);
    assert.equal(bad.result?.isError, true, `Expected isError:true for ${JSON.stringify(badArgs)}`);
    assert.equal(bad.result?._meta?.sandboxCode, 'INVALID_PARAMS', `Expected INVALID_PARAMS for ${JSON.stringify(badArgs)}`);
  }
});

// ---------------------------------------------------------------------------
// #35 — MCP JSON scatterLayers are packed and actually drawn in render & lint
// ---------------------------------------------------------------------------
test('#35: MCP gelatin_lint and gelatin_render_still pack JSON scatterLayers so instances are actually drawn', async () => {
  const mesh = geom.bevelBox(1.5, 1.5, 1.5, 0.04, 1);
  const plain = {
    objects: [],
    scatterLayers: [
      {
        id: 'walls',
        mesh,
        material: { id: 'wallMat', color: '#dd4422' },
        records: [{ pos: [0, 0.75, 0], scale: 1 }, { pos: [2.2, 0.75, 0], scale: 1 }],
      },
    ],
  };
  const camera = { eye: [1.1, 1.4, 5], target: [1.1, 0.75, 0], fovDeg: 45 };

  const linted = await callMcp('gelatin_lint', { scene: plain, opts: { camera, checkGrounding: false } });
  assert.equal(linted.error, undefined, JSON.stringify(linted));
  assert.equal(linted.result.isError, false);
  const scatterErrs = linted.result.structuredContent.diagnostics.filter((d) => d.code === 'INVALID_SCATTER');
  assert.equal(scatterErrs.length, 0);

  const rendered = await callMcp('gelatin_render_still', { scene: plain, camera, width: 64, height: 48 });
  assert.equal(rendered.error, undefined, JSON.stringify(rendered));
  assert.equal(rendered.result.isError, false);
  assert.ok(rendered.result.structuredContent.stats.trianglesRasterized > 0, 'JSON scatter layers must rasterize triangles');
  assert.ok(rendered.result.structuredContent.coverage.sceneCoveragePercent > 5, 'JSON scatter layers must cover non-zero screen pixels');
});

// ---------------------------------------------------------------------------
// #36 — Custom webgpuRenderer accepts bare Uint8Array & preserves omittedFeatures
// ---------------------------------------------------------------------------
test('#36: gelatin_render_still webgpuRenderer accepts bare Uint8Array and preserves omittedFeatures/stats/coverage', async () => {
  const scene = createScene('studio');
  scene.add('box', geom.bevelBox(1, 1, 1, 0.04, 1), { id: 'm', color: '#4488cc' });
  const fakePng = encodePNG(new Uint8Array(16 * 16 * 4).fill(200), 16, 16);

  // Case A: bare Uint8Array return
  let seenReq = null;
  const bareAns = await callMcp(
    'gelatin_render_still',
    { scene, backend: 'webgpu', width: 16, height: 16, aov: 'normal', environment: 'outdoor' },
    {
      webgpuRenderer: async (req) => {
        seenReq = req;
        return fakePng;
      },
    },
  );
  assert.equal(bareAns.error, undefined, JSON.stringify(bareAns));
  assert.equal(bareAns.result.isError, false);
  assert.equal(bareAns.result.structuredContent.backend, 'webgpu');
  assert.equal(bareAns.result.structuredContent.pngBytes, fakePng.byteLength);
  assert.equal(seenReq.aov, 'normal');
  assert.equal(seenReq.environment, 'outdoor');
  assert.equal(seenReq.ir, null);
  assert.equal(seenReq.camera, null);

  // Case B: object return with omittedFeatures, stats, coverage
  const objAns = await callMcp(
    'gelatin_render_still',
    { scene, backend: 'webgpu', width: 16, height: 16 },
    {
      webgpuRenderer: async () => ({
        png: fakePng,
        omittedFeatures: ['fog', 'volumetrics'],
        stats: { draws: 3 },
        coverage: { sceneCoveragePercent: 42 },
      }),
    },
  );
  assert.equal(objAns.result.isError, false);
  assert.deepEqual(objAns.result.structuredContent.omittedFeatures, ['fog', 'volumetrics']);
  assert.deepEqual(objAns.result.structuredContent.stats, { draws: 3 });
  assert.deepEqual(objAns.result.structuredContent.coverage, { sceneCoveragePercent: 42 });
});

// ---------------------------------------------------------------------------
// #37 — Cross-process GPU mutex mutual exclusion on stale reclaim + Windows EPERM retry
// ---------------------------------------------------------------------------
test('#37: acquireGpuLock prevents dual-holder reclaim races, maintains live heartbeat, and retries transient EPERM', async (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-lock-p2-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));

  // Case A: 4 concurrent waiters racing to reclaim a dead-PID lock -> strict mutual exclusion (maxActive === 1)
  const lockPath = path.join(dir, 'gpu.lock');
  fs.writeFileSync(lockPath, JSON.stringify({ pid: 999_999_999, token: 'dead-token', host: os.hostname(), createdAt: Date.now() - 60_000 }));

  let active = 0;
  let maxActive = 0;
  await Promise.all(
    Array.from({ length: 4 }, (_, i) => (async () => {
      const h = await acquireGpuLock({ lockPath, pollMs: 5, timeoutMs: 5000, label: `w${i}` });
      active++;
      if (active > maxActive) maxActive = active;
      await new Promise((r) => setTimeout(r, 25));
      active--;
      h.release();
    })()),
  );
  assert.equal(maxActive, 1, `Two waiters held the lock at the same time (maxActive=${maxActive})`);
  assert.equal(fs.existsSync(lockPath), false, 'lockfile cleaned up after all holders release');

  // Case B: live holder refreshes mtime heartbeat so waiter cannot steal even after > staleMs
  const hbPath = path.join(dir, 'hb.lock');
  const h1 = await acquireGpuLock({ lockPath: hbPath, pollMs: 10, staleMs: 240, timeoutMs: 2000, label: 'holder' });
  try {
    await assert.rejects(
      () => acquireGpuLock({ lockPath: hbPath, pollMs: 15, staleMs: 240, timeoutMs: 360, label: 'waiter' }),
      /Timed out/,
      'waiter must not steal a live holder whose heartbeat refreshes mtime',
    );
  } finally {
    h1.release();
  }

  // Case C: transient Windows EPERM on openSync/readFileSync is retried instead of crashing
  const epermPath = path.join(dir, 'eperm.lock');
  let injected = 0;
  const origOpen = fs.openSync;
  t.mock.method(fs, 'openSync', (p, flags, ...rest) => {
    if (p === epermPath && flags === 'wx' && injected < 2) {
      injected++;
      const err = new Error('EPERM: operation not permitted');
      err.code = 'EPERM';
      throw err;
    }
    return origOpen.call(fs, p, flags, ...rest);
  });
  const hPerm = await acquireGpuLock({ lockPath: epermPath, pollMs: 5, timeoutMs: 2000, label: 'eperm' });
  hPerm.release();
  assert.equal(injected, 2, 'must retry past transient EPERM and acquire lock');
});

// ---------------------------------------------------------------------------
// #38 — isError results conform to the tool's declared outputSchema
// ---------------------------------------------------------------------------
function checkOutputSchema(val, schema) {
  assert.equal(typeof val, 'object');
  assert.ok(val !== null);
  const branches = Array.isArray(schema.anyOf) ? schema.anyOf : [{ required: schema.required ?? [] }];
  const matched = branches.some((br) => {
    for (const req of br.required ?? []) {
      if (!Object.hasOwn(val, req)) return false;
    }
    for (const [k, prop] of Object.entries(br.properties ?? {})) {
      if (prop.const !== undefined && val[k] !== prop.const) return false;
    }
    return true;
  });
  assert.ok(matched, `Value ${JSON.stringify(val)} failed outputSchema anyOf: ${JSON.stringify(branches)}`);
  for (const [k, prop] of Object.entries(schema.properties ?? {})) {
    if (val[k] === undefined) continue;
    if (prop.type) {
      const types = Array.isArray(prop.type) ? prop.type : [prop.type];
      const actual = val[k] === null ? 'null' : Array.isArray(val[k]) ? 'array' : typeof val[k];
      assert.ok(types.some((t) => (t === 'integer' ? Number.isInteger(val[k]) : t === actual)), `Field "${k}" type mismatch`);
    }
  }
}

test('#38: isError tool results carry structuredContent that validates against declared outputSchema', async () => {
  const byName = new Map(MCP_TOOLS.map((t) => [t.name, t]));
  const doc = { base: { a: { generator: 'bevelBox', params: { size: [1, 1, 1] }, pos: [0, 0.5, 0] } } };

  const planErr = await callMcp('gelatin_plan_patch', { ir: doc, patch: { op: 'set_parm', target: 'a' } });
  assert.equal(planErr.result.isError, true);
  checkOutputSchema(planErr.result.structuredContent, byName.get('gelatin_plan_patch').outputSchema);

  const renderErr = await callMcp('gelatin_render_still', { scene: { objects: [] } });
  assert.equal(renderErr.result.isError, true);
  checkOutputSchema(renderErr.result.structuredContent, byName.get('gelatin_render_still').outputSchema);
});

// ---------------------------------------------------------------------------
// #82 — Rapier applyImpulse / applyForce subtracts floating-origin sector offset
// ---------------------------------------------------------------------------
test('#82: Rapier applyImpulse and applyForce convert world point to sector-local (zero bogus torque under floatingOrigin)', async (t) => {
  const RAPIER = await loadRapierIfAvailable();
  if (!RAPIER) { t.skip('@dimforge/rapier3d-compat not installed'); return; }

  const w = createPhysicsWorld({
    rapier: RAPIER,
    gravity: [0, 0, 0],
    floatingOrigin: { initialFocus64: [2048, 0, 0] },
  });
  w.addBody({ id: 'b1', type: 'dynamic', shape: 'box', pos: [2048, 1, 0], halfExtents: [0.5, 0.5, 0.5], mass: 1 });
  w.addBody({ id: 'b2', type: 'dynamic', shape: 'box', pos: [2048, 4, 0], halfExtents: [0.5, 0.5, 0.5], mass: 1 });
  w.addBody({ id: 'b3', type: 'dynamic', shape: 'box', pos: [2048, 7, 0], halfExtents: [0.5, 0.5, 0.5], mass: 1 });
  w.step(1 / 60);

  // Impulse through exact world COM -> pure linear motion, zero angular velocity!
  w.applyImpulse('b1', [0, 0, 1], [2048, 1, 0]);
  // Force through exact world COM -> pure linear motion, zero angular velocity!
  w.applyForce('b2', [0, 0, 12], [2048, 4, 0]);
  // Off-center impulse (+0.5 m in X) -> produces clean torque around -Y
  w.applyImpulse('b3', [0, 0, 1], [2048.5, 7, 0]);
  w.step(1 / 60);

  const s1 = w.getBodyState('b1');
  assert.ok(s1.linVel[2] > 0.5, `b1 should accelerate in +Z, got ${s1.linVel}`);
  for (let k = 0; k < 3; k++) closeTo(s1.angVel[k], 0, 1e-4, `b1 angVel[${k}] after center applyImpulse`);

  const s2 = w.getBodyState('b2');
  assert.ok(s2.linVel[2] > 0.05, `b2 should accelerate in +Z, got ${s2.linVel}`);
  for (let k = 0; k < 3; k++) closeTo(s2.angVel[k], 0, 1e-4, `b2 angVel[${k}] after center applyForce`);

  const s3 = w.getBodyState('b3');
  assert.ok(Math.abs(s3.angVel[1]) > 0.5 && Math.abs(s3.angVel[1]) < 10, `b3 off-center torque should be realistic, got ${s3.angVel[1]}`);
  w.dispose();
});

// ---------------------------------------------------------------------------
// #83 — Heightfield sphere/capsule casts match trimesh even when centre overhangs edges
// ---------------------------------------------------------------------------
test('#83: heightfield sphere & capsule casts hit when centre is outside grid bounds (hf-edge3 + 1000-cast differential)', () => {
  const heights = new Float32Array(16); // flat 4x4 at y = 0, x/z in [-1.5, 1.5]
  const wHf = createSpatialWorld();
  wHf.addBody({ id: 'hf', type: 'static', shape: { type: 'heightfield', heights, cols: 4, rows: 4, sizeX: 3, sizeZ: 3, originX: -1.5, originZ: -1.5 } });

  const wBox = createSpatialWorld();
  wBox.addBody({ id: 'box', type: 'static', shape: 'box', pos: [0, -0.5, 0], halfExtents: [1.5, 0.5, 1.5] });

  // Exact hf-edge3 repro: ball r=0.5 at [1.7, 2, 1.2], dir [0.02, -1, -1]
  const hHf = wHf.sphereCast([1.7, 2, 1.2], [0.02, -1, -1], 0.5, 10);
  const hBox = wBox.sphereCast([1.7, 2, 1.2], [0.02, -1, -1], 0.5, 10);
  assert.equal(hBox.hit, true);
  assert.equal(hHf.hit, true, 'heightfield sphereCast must hit when centre overhangs edge by 0.2 m');
  closeTo(hHf.distance, hBox.distance, 1e-3, 'hf-edge3 distance vs box');

  // Build identical trimesh of the 4x4 heightfield and run 1,000 randomized overhanging sphere casts
  const positions = new Float32Array(16 * 3);
  for (let z = 0; z < 4; z++) {
    for (let x = 0; x < 4; x++) {
      const i = (z * 4 + x) * 3;
      positions[i] = -1.5 + x; positions[i + 1] = 0; positions[i + 2] = -1.5 + z;
    }
  }
  const indices = [];
  for (let z = 0; z < 3; z++) {
    for (let x = 0; x < 3; x++) {
      const a = z * 4 + x, b = a + 1, c = a + 4, d = c + 1;
      if (((x + z) & 1) === 0) indices.push(a, c, d, a, d, b);
      else indices.push(a, c, b, b, c, d);
    }
  }
  const wTri = createSpatialWorld();
  wTri.addBody({ id: 'tri', type: 'static', shape: { type: 'trimesh', positions, indices } });

  let seed = 1337;
  const rand = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
  let disagreements = 0;
  for (let i = 0; i < 1000; i++) {
    const ox = (rand() - 0.5) * 4.4; // [-2.2, 2.2] — overhangs all edges!
    const oy = 0.6 + rand() * 2.5;
    const oz = (rand() - 0.5) * 4.4;
    const dx = (rand() - 0.5) * 2;
    const dy = -0.3 - rand() * 1.5;
    const dz = (rand() - 0.5) * 2;
    const r = 0.2 + rand() * 0.4;
    const a = wHf.sphereCast([ox, oy, oz], [dx, dy, dz], r, 10);
    const b = wTri.sphereCast([ox, oy, oz], [dx, dy, dz], r, 10);
    if (a.hit !== b.hit || (a.hit && Math.abs(a.distance - b.distance) > 2e-3)) disagreements++;
  }
  assert.equal(disagreements, 0, `Expected 0 sphereCast disagreements vs trimesh, got ${disagreements}`);
  wHf.dispose(); wBox.dispose(); wTri.dispose();
});

// ---------------------------------------------------------------------------
// #84 — drapeCloth / dropToRest scalar gravity, typed options, supportPoints: Vec3[]
// ---------------------------------------------------------------------------
test('#84: dropToRest and drapeCloth accept scalar gravity, honor maxSteps/iterations/settle*, and warn on unknown keys', (t) => {
  const warns = [];
  t.mock.method(console, 'warn', (...a) => warns.push(a.join(' ')));

  const box = geom.bevelBox(1, 1, 1, 0.04, 1);
  // Scalar gravity works and maxSteps: 3 caps steps at 3
  const r1 = dropToRest(box, null, { gravity: -9.81, groundY: 0, pos: [0, 2, 0], maxSteps: 3, iterations: 4 });
  assert.equal(r1.steps, 3, 'dropToRest must honor maxSteps: 3');

  // Full settle with scalar gravity, settleVel/settleAngVel, and Vec3[] supportPoints
  const r2 = dropToRest(box, null, { gravity: -9.81, groundY: 0, pos: [0, 0.8, 0], settleVel: 0.05, settleAngVel: 0.1 });
  assert.equal(r2.settled, true);
  assert.ok(Array.isArray(r2.supportPoints) && r2.supportPoints.length > 0, 'supportPoints must be a Vec3[] array');
  assert.equal(r2.supportPoints[0].length, 3);

  // drapeCloth scalar gravity + settleThreshold alias
  const cloth = geom.plane(1, 1, 4, 4);
  const c1 = drapeCloth(cloth, [], { gravity: -9.81, groundY: 0, settleThreshold: 1e9, minSteps: 1, steps: 50 });
  assert.equal(c1.settled, true);
  assert.equal(c1.stepsRun, 1, 'drapeCloth must honor settleThreshold alias');

  // Unknown option key emits a warning instead of silent ignore
  dropToRest(box, null, { gravity: -9.81, groundY: 0, maxSteps: 1, bogusOptionXYZ: 123 });
  assert.ok(warns.some((w) => w.includes('bogusOptionXYZ')), 'unknown option key should warn');
});

// ---------------------------------------------------------------------------
// #85 — Async textures trigger onNeedsFrame on WebGL 2 (continuous:false) and Software
// ---------------------------------------------------------------------------
test('#85: async textures trigger onNeedsFrame automatically on WebGL 2 and Software backends', async () => {
  // Deferred async texture via fake fetch + createImageBitmap
  let resolveFetch;
  const origFetch = globalThis.fetch;
  const origBitmap = globalThis.createImageBitmap;
  const pngBytes = encodePNG(new Uint8Array(4 * 4 * 4).fill(200), 4, 4);
  globalThis.fetch = () => new Promise((r) => { resolveFetch = r; });
  globalThis.createImageBitmap = async () => ({ width: 4, height: 4, close() {} });

  try {
    // 1. WebGL 2
    let glFrames = 0;
    const glCanvas = webgl2Canvas(64, 48);
    const glRenderer = new WebGl2FallbackRenderer(glCanvas, { onNeedsFrame: () => { glFrames++; } });
    await glRenderer.init(glCanvas);
    const scGl = createScene('studio');
    scGl.add('card', geom.bevelBox(1, 1, 1, 0.04, 1), { id: 'm', baseColorTexture: 'https://example.invalid/wood-gl.png' });
    glRenderer.setScene(scGl);
    glFrames = 0;
    resolveFetch({ ok: true, status: 200, arrayBuffer: async () => pngBytes.buffer.slice(pngBytes.byteOffset, pngBytes.byteOffset + pngBytes.byteLength), blob: async () => new Blob([pngBytes]) });
    await glRenderer.whenTexturesReady();
    await new Promise((r) => setTimeout(r, 10));
    assert.ok(glFrames >= 1, `WebGL 2 must call onNeedsFrame after async texture resolves (got ${glFrames})`);
    glRenderer.dispose();

    // 2. Software
    let swFrames = 0;
    const swCanvas = makeSoftwareCanvas(64, 48);
    const swRenderer = new SoftwareRenderer(swCanvas, { onNeedsFrame: () => { swFrames++; } });
    await swRenderer.init(swCanvas);
    const scSw = createScene('studio');
    scSw.add('card', geom.bevelBox(1, 1, 1, 0.04, 1), { id: 'm', baseColorTexture: 'https://example.invalid/wood-sw.png' });
    swRenderer.setScene(scSw);
    swRenderer.render({ eye: [0, 0, 4], target: [0, 0, 0], fovDeg: 45 }, 0);
    swFrames = 0;
    resolveFetch({ ok: true, status: 200, arrayBuffer: async () => pngBytes.buffer.slice(pngBytes.byteOffset, pngBytes.byteOffset + pngBytes.byteLength), blob: async () => new Blob([pngBytes]) });
    await new Promise((r) => setTimeout(r, 30));
    assert.ok(swFrames >= 1, `SoftwareRenderer must call onNeedsFrame after async texture resolves (got ${swFrames})`);
    swRenderer.dispose();
  } finally {
    if (origFetch === undefined) delete globalThis.fetch; else globalThis.fetch = origFetch;
    if (origBitmap === undefined) delete globalThis.createImageBitmap; else globalThis.createImageBitmap = origBitmap;
  }
});

// ---------------------------------------------------------------------------
// #86 — Transform gizmo respects transform.matrix and 4-number rot quaternions
// ---------------------------------------------------------------------------
test('#86: createTransformGizmo reads transform.matrix and 4-number rot quaternions without teleporting or re-rotating', () => {
  const matM = mat4.fromTRS([3, 0, 0], [0, 0, 0], [1, 1, 1]);
  const qYaw90 = [0, Math.SQRT1_2, 0, Math.SQRT1_2];
  const scene = {
    objects: [
      { id: 'matObj', mesh: geom.bevelBox(1, 1, 1, 0.02, 1), transform: { matrix: matM } },
      { id: 'quatObj', mesh: geom.bevelBox(1, 1, 1, 0.02, 1), transform: { pos: [0, 0, 0], rot: [...qYaw90], scale: [1, 1, 1] } },
    ],
  };
  const updates = [];
  const fakeViewer = {
    scene,
    getCamera: () => ({ eye: [3, 2, 10], target: [3, 0, 0], fovDeg: 45, up: [0, 1, 0] }),
    updateTransform(id, patch) {
      const o = scene.objects.find((x) => x.id === id);
      if (!o) return;
      updates.push({ id, patch });
      if (o.transform.matrix && patch.pos) {
        o.transform.matrix[12] = patch.pos[0];
        o.transform.matrix[13] = patch.pos[1];
        o.transform.matrix[14] = patch.pos[2];
      } else if (patch.pos) {
        o.transform.pos = [...patch.pos];
      }
    },
    add() {}, remove() {}, setVisible() {},
  };

  // Case A: matrix-placed object -> gizmo handles sit at x=3 (not origin!), dragging X +1 m moves x=3 -> x=4
  const gz1 = createTransformGizmo(fakeViewer, { mode: 'translate' });
  gz1.attach('matObj');
  assert.equal(gz1.hitTestRay([3.6, 0, 5], [0, 0, -1]), 'X', 'gizmo X handle must be at x=3..4 (not at origin!)');
  assert.equal(gz1.startDrag([3.6, 0, 5], [0, 0, -1]), true);
  gz1.updateDrag([4.6, 0, 5], [0, 0, -1]);
  gz1.endDrag();
  const matUpdate = updates.findLast((u) => u.id === 'matObj');
  assert.ok(matUpdate, 'matObj should receive translate update');
  closeTo(matUpdate.patch.pos[0], 4.0, 1e-2, 'matrix object must translate from x=3 to x=4 (not x=1)');
  assert.equal(matUpdate.patch.rot, undefined);
  assert.equal(matUpdate.patch.quat, undefined);
  gz1.dispose();

  // Case B: 4-number rot quaternion object -> pure translate drag never re-rotates it
  const gz2 = createTransformGizmo(fakeViewer, { mode: 'translate' });
  gz2.attach('quatObj');
  assert.equal(gz2.startDrag([0.6, 0, 5], [0, 0, -1]), true);
  gz2.updateDrag([1.6, 0, 5], [0, 0, -1]);
  gz2.endDrag();
  const qUpdate = updates.findLast((u) => u.id === 'quatObj');
  assert.ok(qUpdate, 'quatObj should receive translate update');
  closeTo(qUpdate.patch.pos[0], 1.0, 1e-2, 'quatObj should translate to x=1');
  assert.equal(qUpdate.patch.rot, undefined, 'translate must not overwrite 4-number rot');
  assert.equal(qUpdate.patch.quat, undefined, 'translate must not overwrite quat');
  assert.deepEqual(scene.objects[1].transform.rot, qYaw90, '4-number rot quaternion must stay at exact 90 deg yaw');
  gz2.dispose();
});

// ---------------------------------------------------------------------------
// #87 — viewer.addText on Software / WebGL 2 draws transparent coverage (no opaque black box)
// ---------------------------------------------------------------------------
test('#87: viewer.addText fallback uses coverage texture so background around glyphs is unchanged on Software backend', async () => {
  const sc = createScene('studio');
  sc.add('backdrop', geom.bevelBox(10, 10, 0.2, 0.02, 1), { id: 'bg', color: '#22aa44', unlit: true }, { pos: [0, 0, -1] });

  const canvas = makeSoftwareCanvas(96, 64);
  const viewer = await mountViewer(canvas, sc, {
    preferredBackend: 'software',
    strictBackend: true,
    continuous: false,
    autoFrame: false,
    camera: { eye: [0, 0, 3], target: [0, 0, 0], fovDeg: 45 },
  });
  try {
    await viewer.advance(0);
    const before = new Uint8ClampedArray(viewer.renderer.frame.rgba);

    const textHandle = await viewer.addText('title', 'I', { pos: [0, 0, 0.2], fontSize: 1.0, color: '#ffffff' });
    await viewer.advance(0);
    const after = viewer.renderer.frame.rgba;

    // Verify fallback text material carries alpha-coverage texture (alpha=0 outside glyph, alpha=255 white inside)
    const textObj = viewer.renderer.scene.objects.find((o) => o.id === 'title');
    assert.ok(textObj?.material?.baseColorTexture?.rgba, 'fallback text must attach coverage RGBA texture');
    const tex = textObj.material.baseColorTexture.rgba;
    let transparentPx = 0, opaqueWhitePx = 0;
    for (let i = 0; i < tex.length; i += 4) {
      if (tex[i + 3] === 0) transparentPx++;
      else if (tex[i + 3] === 255 && tex[i] === 255 && tex[i + 1] === 255 && tex[i + 2] === 255) opaqueWhitePx++;
    }
    assert.ok(transparentPx > 1000, `coverage texture must have transparent background pixels (got ${transparentPx})`);
    assert.ok(opaqueWhitePx > 50, `coverage texture must have opaque white glyph pixels (got ${opaqueWhitePx})`);

    // Count pixels in the central glyph quad region: must have unchanged green background pixels AND bright white glyph pixels (NOT black!)
    let unchangedGreen = 0, whiteGlyph = 0, darkBlack = 0;
    for (let y = 16; y < 48; y++) {
      for (let x = 28; x < 68; x++) {
        const o = (y * 96 + x) * 4;
        const r = after[o], g = after[o + 1], b = after[o + 2];
        if (Math.abs(r - before[o]) <= 2 && Math.abs(g - before[o + 1]) <= 2 && Math.abs(b - before[o + 2]) <= 2 && g > r + 40) {
          unchangedGreen++;
        } else if (r > 180 && g > 180 && b > 180) {
          whiteGlyph++;
        } else if (r < 25 && g < 25 && b < 25) {
          darkBlack++;
        }
      }
    }
    assert.ok(unchangedGreen > 200, `background pixels around glyph must remain unchanged green (got ${unchangedGreen})`);
    assert.ok(whiteGlyph > 10, `white glyph pixels must appear (got ${whiteGlyph})`);
    assert.equal(darkBlack, 0, `no opaque dark black box pixels may cover the background (got ${darkBlack})`);
    textHandle.dispose();
  } finally {
    viewer.dispose();
  }
});

// ---------------------------------------------------------------------------
// #88 — viewer.renderToTexture works after automatic WebGPU -> WebGL 2 switch
// ---------------------------------------------------------------------------
test('#88: viewer.renderToTexture succeeds after permanent WebGPU device loss switches to WebGL 2', async (t) => {
  installFakeGpu();
  t.mock.method(console, 'warn', () => {});
  const scene = createScene('studio');
  scene.add('cube', geom.bevelBox(1, 1, 1, 0.04, 1), { id: 'm', color: '#cc4433' });

  const gpuCanvas = makeGpuCanvas(64, 48);
  const glCanvas = webgl2Canvas(64, 48);
  // Allow both WebGPU init and subsequent WebGL 2 fallback on the same canvas
  const origGetContext = gpuCanvas.getContext.bind(gpuCanvas);
  gpuCanvas.getContext = (kind, ...args) => (kind === 'webgl2' ? glCanvas.getContext('webgl2', ...args) : origGetContext(kind, ...args));

  const viewer = await mountViewer(gpuCanvas, scene, {
    preferredBackend: 'webgpu',
    continuous: false,
    autoFrame: false,
    recoveryBackoffMs: 1,
  });
  try {
    assert.equal(viewer.backend, 'webgpu');
    // Trigger permanent device loss -> automatic switch to WebGL 2
    await viewer.renderer.opts.onDeviceLostPermanent(new Error('simulated permanent TDR'));
    assert.equal(viewer.backend, 'webgl2', 'viewer must have switched to webgl2');

    // renderToTexture must NOT throw `ctx.softwarePicture is not a function`
    const shot = await viewer.renderToTexture({ eye: [0, 1, 4], target: [0, 0, 0], fovDeg: 45 }, { width: 32, height: 24 });
    assert.ok(shot && shot.width === 32 && shot.height === 24, 'renderToTexture must return a valid 32x24 frame');
    assert.ok(shot.rgba && shot.rgba.length === 32 * 24 * 4, 'renderToTexture must return RGBA pixel buffer');
  } finally {
    viewer.dispose();
  }
});

// ---------------------------------------------------------------------------
// #89 — RuntimeSdfAtlas grows past ~225 unique glyphs and warns once at hard cap
// ---------------------------------------------------------------------------
test('#89: RuntimeSdfAtlas grows dynamically beyond initial capacity and warns once if capped atlas fills', (t) => {
  const warns = [];
  t.mock.method(console, 'warn', (...a) => warns.push(a.join(' ')));

  // Start with 256x256 (holds ~12 glyphs) and insert 300 distinct glyphs -> must grow cleanly, 0 empty glyphs!
  const atlas = new RuntimeSdfAtlas({ fontFamily: 'sans-serif', size: 256, maxSize: 2048 });
  for (let i = 0; i < 300; i++) {
    const ch = String.fromCodePoint(0x4e00 + i);
    const g = atlas.ensureGlyph(ch);
    assert.ok(g.w > 0 && g.h > 0, `glyph ${i} must have non-zero size after atlas growth`);
    assert.ok(g.u1 > g.u0 && g.v1 > g.v0, `glyph ${i} must have valid UV rect`);
  }
  assert.ok(atlas.atlasW > 256 && atlas.resizeVersion >= 1, `atlas must have grown (size=${atlas.atlasW}, resizeVersion=${atlas.resizeVersion})`);
  // All previously packed glyphs must have rescaled UVs strictly within [0, 1]
  for (const g of atlas.glyphs.values()) {
    assert.ok(g.u0 >= 0 && g.u1 <= 1 && g.v0 >= 0 && g.v1 <= 1);
  }

  // Capped atlas at maxSize: 128 must emit warnOnce when full instead of failing silently
  const tiny = new RuntimeSdfAtlas({ fontFamily: 'tiny-capped-test', size: 128, maxSize: 128 });
  for (let i = 0; i < 40; i++) tiny.ensureGlyph(String.fromCodePoint(0x3041 + i));
  assert.ok(warns.some((w) => w.includes('atlas is full')), 'capped RuntimeSdfAtlas must emit warnOnce when full');
});

// ---------------------------------------------------------------------------
// #94 — Stale dual-quaternion palette after dqs -> lbs -> dqs
// ---------------------------------------------------------------------------
test('#94: switching dqs -> lbs -> pose update -> dqs recomputes dual-quaternion palette on skeleton and model mixer', () => {
  const skel = createSkeleton(
    [
      { name: 'root', parent: -1, pos: [0, 0, 0], rot: [0, 0, 0, 1] },
      { name: 'arm', parent: 0, pos: [0, 1, 0], rot: [0, 0, 0, 1] },
    ],
    { skinningMode: 'dqs' },
  );
  const mesh = {
    positions: new Float32Array([0, 1, 0]),
    normals: new Float32Array([0, 1, 0]),
    joints: new Uint16Array([1, 0, 0, 0]),
    weights: new Float32Array([1, 0, 0, 0]),
  };

  skel.setSkinningMode('lbs');
  skel.setJointPose('arm', { pos: [2, 1, 0] });
  skel.update();
  const lbsOut = skel.skinVertices(mesh).positions;
  closeTo(lbsOut[0], 2, 1e-4, 'LBS x');

  skel.setSkinningMode('dqs');
  const dqsOut = skel.skinVertices(mesh).positions;
  closeTo(dqsOut[0], 2, 1e-4, 'DQS x after dqs->lbs->dqs must match moved pose');
  closeTo(dqsOut[1], 1, 1e-4, 'DQS y after dqs->lbs->dqs');

  // Model-rig mixer path (`mixer.setSkinningMode`)
  const mSkel = createSkeleton(
    [
      { name: 'root', parent: -1, pos: [0, 0, 0], rot: [0, 0, 0, 1] },
      { name: 'arm', parent: 0, pos: [0, 1, 0], rot: [0, 0, 0, 1] },
    ],
    { skinningMode: 'dqs' },
  );
  const mixer = createAnimationMixer(mSkel, { skinningMode: 'dqs' });
  const moveClip = createAnimationClip('slide', [
    { target: 'arm', path: 'translation', times: [0, 1], values: [0, 1, 0, 4, 1, 0] },
  ]);
  mixer.play(moveClip);
  mixer.setSkinningMode('lbs');
  mixer.update(0.5);
  mixer.setSkinningMode('dqs');
  const dq = mixer.getDualQuatPalette();
  assert.ok(dq && Math.abs(dq[12]) > 0.5, `mixer dualQuatPalette must reflect translated arm after dqs->lbs->dqs (got dq[12]=${dq?.[12]})`);
});

// ---------------------------------------------------------------------------
// #95 — crossFadeTo with additive target keeps override base clip at full weight
// ---------------------------------------------------------------------------
test('#95: crossFadeTo with blendMode:"additive" preserves active override base clip at full weight', () => {
  const skel = createSkeleton([{ name: 'root', parent: -1, pos: [0, 0, 0], rot: [0, 0, 0, 1] }]);
  const mixer = createAnimationMixer(skel);
  const walk = createAnimationClip('walk', [{ target: 'root', path: 'translation', times: [0, 1], values: [0, 0, 0, 2, 0, 0] }]);
  const breathe = createAnimationClip('breathe', [{ target: 'root', path: 'translation', times: [0, 1], values: [0, 0, 0, 0, 0.1, 0] }]);
  mixer.addClip(walk);
  mixer.addClip(breathe);

  const walkAct = mixer.play('walk');
  const breatheAct = mixer.crossFadeTo('breathe', 0.2, { blendMode: 'additive' });
  mixer.update(0.3);

  assert.equal(walkAct.active, true, 'override base clip "walk" must stay active');
  closeTo(walkAct.weight, 1, 1e-4, 'override base clip "walk" must remain at full weight 1');
  assert.equal(breatheAct.active, true, 'additive clip "breathe" must fade in');
  closeTo(breatheAct.weight, 1, 1e-4, 'additive clip "breathe" weight after fade');
});

// ---------------------------------------------------------------------------
// #96 — State machine trigger()/setParam() on undeclared names are visible to when()
// ---------------------------------------------------------------------------
test('#96: state machine trigger() and setParam() on undeclared parameter names fire transitions cleanly', () => {
  const skel = createSkeleton([{ name: 'root', parent: -1, pos: [0, 0, 0], rot: [0, 0, 0, 1] }]);
  const mixer = createAnimationMixer(skel);
  const mk = (name) => createAnimationClip(name, [{ target: 'root', path: 'translation', times: [0, 1], values: [0, 0, 0, 0, 1, 0] }]);
  mixer.addClip(mk('idle'));
  mixer.addClip(mk('jump'));
  mixer.addClip(mk('run'));

  // No `params` block declared at all!
  const sm = createAnimationStateMachine(mixer, {
    initial: 'idle',
    states: { idle: { clip: 'idle' }, jump: { clip: 'jump' }, run: { clip: 'run' } },
    transitions: [
      { from: 'idle', to: 'jump', duration: 0, when: (p) => p.jump },
      { from: 'jump', to: 'run', duration: 0, when: (p) => p.speed > 1 },
    ],
  });

  sm.trigger('jump');
  assert.equal(sm.getParam('jump'), true);
  sm.update(0.016);
  assert.equal(sm.getState(), 'jump', 'undeclared trigger("jump") must be visible to when() and fire transition');
  assert.equal(sm.getParam('jump'), false, 'undeclared trigger("jump") must auto-reset after firing');

  sm.setParam('speed', 2.5);
  sm.update(0.016);
  assert.equal(sm.getState(), 'run', 'undeclared setParam("speed") must be visible to when() and fire transition');
});
