// Phase 1 tests: dirty-flagged integer-ID constraint solver + GJK + JPS reachability,
// SAP broadphase & zero-unpacking scatter linter, connected-component incremental IR patching + giVolumes,
// and MCP 2025-11-25 protocol negotiation, outputSchema/annotations, atomic PNG, WebGPU/software render_still,
// gelatin_step_sim, and gelatin_check_walkability.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { PassThrough } from 'node:stream';
import { test } from 'node:test';

import { lintScene, startMcpServer } from '../src/agent/index.mjs';
import { handleMcpRequest, MCP_TOOLS } from '../src/agent/mcp.mjs';
import { moveToGap, obbDistance } from '../src/constraints/boxes.mjs';
import { checkReachability, constrain as C, solveConstraints } from '../src/constraints/index.mjs';
import {
  COMPACT_SCATTER_BYTES, createPRNG, createScene, encodePNG, packCompactScatter, packCompactScatterFlat,
} from '../src/core/index.mjs';
import { bevelBox } from '../src/geom/index.mjs';
import { createIR, evaluateIR, hashIR, materializeIRToScene, planPatch } from '../src/ir/index.mjs';
import { solveIR, solveIRIncremental } from '../src/ir/scene.mjs';

const DEG = Math.PI / 180;
const boxEntry = (width, height, length, more = {}) => ({
  generator: 'bevelBox',
  params: { width, height, length, bevel: 0 },
  ...more,
});
const rpc = (method, params, id = 1) => ({ jsonrpc: '2.0', id, method, params });
const callTool = (name, args = {}, opts = {}) => handleMcpRequest(rpc('tools/call', { name, arguments: args }), opts);

function tempDir(t) {
  const dir = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-p1-mcp-')));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  return dir;
}

// ===========================================================================
// 1. Constraint Solver: dirty-flagged integer-ID indexing & GJK moveToGap
// ===========================================================================
test('constraints: dirty-flagged integer-ID solver handles large mixed SCCs & chains deterministically', () => {
  const nodes = [
    { id: 'floor', size: [200, 0.2, 200], pos: [0, -0.1, 0], isGround: true },
    { id: 'w_west', size: [0.2, 3, 20], pos: [-4, 1.5, 0] },
    { id: 'w_east', size: [0.2, 3, 20], pos: [4, 1.5, 0] },
  ];
  const rules = [];
  // 20 pairs of mutually facing chairs against opposite walls (20 separate 2-node SCCs)
  for (let i = 0; i < 20; i++) {
    const z = (i - 10) * 0.9;
    nodes.push({ id: `cL_${i}`, size: [0.5, 0.8, 0.5] });
    nodes.push({ id: `cR_${i}`, size: [0.5, 0.8, 0.5] });
    rules.push(
      C.against(`cL_${i}`, 'w_west', { side: '+x', offset: [0, 0, z] }),
      C.ground(`cL_${i}`),
      C.facing(`cL_${i}`, `cR_${i}`),
      C.against(`cR_${i}`, 'w_east', { side: '-x', offset: [0, 0, z] }),
      C.ground(`cR_${i}`),
      C.facing(`cR_${i}`, `cL_${i}`),
    );
  }
  // Plus a 100-box vertical chain
  for (let i = 0; i < 100; i++) {
    nodes.push({ id: `s_${i}`, size: [0.4, 0.4, 0.4], pos: [15, 0, 0] });
    rules.push(i === 0 ? C.ground('s_0') : C.on(`s_${i}`, `s_${i - 1}`));
  }

  const resA = solveConstraints(nodes, rules, [], { checkOverlaps: false });
  assert.deepEqual(resA.conflicts, []);
  assert.ok(Math.abs(resA.resolvedNodes.s_99.pos[1] - (99 * 0.4 + 0.2)) < 1e-5);

  // Shuffled inputs must produce identical resolved coordinates
  const rng = createPRNG(99);
  const shuffle = (arr) => [...arr].sort(() => rng.next() - 0.5);
  const resB = solveConstraints(shuffle(nodes), shuffle(rules), [], { checkOverlaps: false });
  assert.deepEqual(resB.conflicts, []);
  for (const id of Object.keys(resA.resolvedNodes)) {
    for (let k = 0; k < 3; k++) {
      assert.ok(Math.abs(resA.resolvedNodes[id].pos[k] - resB.resolvedNodes[id].pos[k]) < 1e-9, `${id}.pos[${k}]`);
      assert.ok(Math.abs(resA.resolvedNodes[id].rot[k] - resB.resolvedNodes[id].rot[k]) < 1e-9, `${id}.rot[${k}]`);
    }
  }
});

test('constraints: GJK obbDistance and moveToGap are exact on skew, parallel, and missing boxes', () => {
  const obbFrom = (center, halfExtents, yaw = 0, pitch = 0) => {
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const ax0 = [cy, 0, -sy];
    const ax1 = [sy * sp, cp, cy * sp];
    const ax2 = [sy * cp, -sp, cy * cp];
    return { center, axes: [ax0, ax1, ax2], halfExtents };
  };

  // Long nearly-parallel walls at 0.1 deg (classic iterative-projection trap)
  const theta = 0.1 * DEG;
  const w1 = obbFrom([0, 0, 0], [5, 1.5, 0.1], 0);
  const w2 = obbFrom([0, 0, 1], [5, 1.5, 0.1], theta);
  const expectedGap = 1 - 5 * Math.sin(theta) - 0.1 * Math.cos(theta) - 0.1;
  const distRes = obbDistance(w1, w2);
  assert.ok(Math.abs(distRes.distance - expectedGap) < 1e-10, `expected ${expectedGap}, got ${distRes.distance}`);

  // Skew rotated boxes: moveToGap with gap = 0.25 lands at exact 0.25 separation
  const a = obbFrom([0, 0, 0], [1, 0.5, 0.4], 0.4, 0.2);
  const b = obbFrom([0, 0, 0], [0.6, 0.4, 0.7], -0.7, 0.3);
  const resHit = moveToGap(a, b, [0, 1, 0], 0.25);
  assert.equal(resHit.miss, null);
  const placed = { ...b, center: [0, resHit.step, 0] };
  assert.ok(Math.abs(obbDistance(a, placed).distance - 0.25) < 1e-8);

  // Passing beside box A must report exact miss distance
  const farB = obbFrom([5, 0, 0], [0.5, 0.5, 0.5], 0);
  const resMiss = moveToGap(obbFrom([0, 0, 0], [0.5, 0.5, 0.5]), farB, [0, 1, 0], 0);
  assert.ok(resMiss.miss !== null && Math.abs(resMiss.miss - 4) < 1e-8);
});

// ===========================================================================
// 2. Reachability: Jump Point Search (JPS)
// ===========================================================================
test('reachability: JPS solves large flat grid with optimal octile path and minimal exploredNodes', () => {
  const res = checkReachability([0, 0], [30, 20], {
    sampleHeight: () => 0,
    gridStep: 0.5,
    bounds: { min: [-5, -1, -5], max: [35, 5, 25] },
  });
  assert.equal(res.reachable, true);
  assert.equal(res.blockedReason, null);
  assert.equal(res.maxObservedStep, 0);
  assert.equal(res.maxObservedSlopeDeg, 0);
  // Exact octile path length from (0,0) to (30,20): 20*sqrt(2) + 10
  const expectedOctile = 20 * Math.SQRT2 + 10;
  assert.ok(Math.abs(res.pathLength - expectedOctile) < 0.05, `pathLength ${res.pathLength} vs octile ${expectedOctile}`);
  // JPS should pop a tiny fraction of the ~4800 cells on this 80x60 grid!
  assert.ok(res.exploredNodes < 30, `Expected JPS exploredNodes < 30, got ${res.exploredNodes}`);
  assert.ok(res.path.length >= 60, 'reconstructed path retains grid-stepped waypoints');
});

test('reachability: JPS navigates around wall & narrow doorway without obstacle clipping', () => {
  // Wall at x = 8 blocking z in [-12, 12] EXCEPT a 1.6m doorway around z = 0 (z in [-0.8, 0.8])
  const obstacles = [
    { id: 'wall_north', min: [7.6, 0, 0.9], max: [8.4, 3, 14] },
    { id: 'wall_south', min: [7.6, 0, -14], max: [8.4, 3, -0.9] },
  ];
  const res = checkReachability([0, 6], [16, -6], {
    sampleHeight: () => 0,
    obstacles,
    gridStep: 0.5,
    capsuleRadius: 0.3,
    bounds: { min: [-2, -1, -12], max: [18, 5, 12] },
  });
  assert.equal(res.reachable, true);
  assert.equal(res.blockedReason, null);
  // Path must pass through x ~ 8 near the doorway |z| < 0.9
  const doorPts = res.path.filter(([x]) => Math.abs(x - 8) <= 0.55);
  assert.ok(doorPts.length > 0, 'path crosses doorway plane');
  assert.ok(doorPts.every(([, , z]) => Math.abs(z) < 0.9), `doorway pts must clear wall: ${JSON.stringify(doorPts)}`);

  // Seal the doorway completely -> NO_WALKABLE_PATH
  const sealed = checkReachability([0, 6], [16, -6], {
    sampleHeight: () => 0,
    obstacles: [{ id: 'full_wall', min: [7.6, 0, -15], max: [8.4, 3, 15] }],
    gridStep: 0.5,
    bounds: { min: [-2, -1, -12], max: [18, 5, 12] },
  });
  assert.equal(sealed.reachable, false);
  assert.equal(sealed.blockedReason, 'NO_WALKABLE_PATH');
});

test('reachability: JPS handles multi-layer bridge over water and sloped terrain', () => {
  // River channel at x in [4, 12] below waterLevel = 0; bridge spans x in [3.5, 12.5], z in [-1.5, 1.5] at y = 0.5
  const sampleHeight = (x) => (x > 4 && x < 12 ? -2.0 : 0.4);
  const bridge = { id: 'bridge', min: [3.5, 0.2, -1.5], max: [12.5, 0.5, 1.5] };
  const res = checkReachability([0, 0], [16, 0], {
    sampleHeight,
    walkableBoxes: [bridge],
    waterLevel: 0,
    gridStep: 0.5,
    maxStepHeight: 0.35,
  });
  assert.equal(res.reachable, true);
  assert.equal(res.abutmentErrors.length, 2);
  assert.ok(res.abutmentErrors.every((a) => a.ok));
  assert.ok(res.path.some(([x, y]) => x > 6 && x < 10 && Math.abs(y - 0.5) < 1e-4), 'path walks across bridge deck');

  // Gently sloped terrain (20 deg) is walkable; cliff (60 deg) is blocked
  const gentleSlope = checkReachability([0, 0], [10, 0], {
    sampleHeight: (x) => Math.max(0, x) * Math.tan(20 * DEG),
    maxSlopeDeg: 40,
    gridStep: 0.5,
  });
  assert.equal(gentleSlope.reachable, true);
  assert.ok(gentleSlope.maxObservedSlopeDeg > 18 && gentleSlope.maxObservedSlopeDeg < 22);

  const steepCliff = checkReachability([0, 0], [10, 0], {
    sampleHeight: (x) => (x > 5 ? 4 : 0),
    maxSlopeDeg: 40,
    maxStepHeight: 0.35,
    gridStep: 0.5,
    bounds: { min: [-2, -1, -4], max: [12, 6, 4] },
  });
  assert.equal(steepCliff.reachable, false);
  assert.equal(steepCliff.blockedReason, 'NO_WALKABLE_PATH');
});

// ===========================================================================
// 3. Linter: SAP broadphase & zero-unpacking scatter checks
// ===========================================================================
test('linter: SAP broadphase finds exact overlaps across X/Y/Z distributions without O(N^2) blowup', () => {
  const cube = bevelBox(0.8, 0.8, 0.8, 0);
  const grey = { color: '#808080' };

  // Test all 3 dominant axes (X line, Y tower, Z corridor) with 1,200 objects + 2 known overlaps + 1 coincident
  for (const axis of [0, 1, 2]) {
    const scene = createScene();
    for (let i = 0; i < 400; i++) {
      const pos = [0, 0.4, 0];
      pos[axis] = i * 2.0 + 0.4;
      scene.add(`p_${i}`, cube, grey, { pos, floatingAllowed: true });
    }
    // Deliberate overlap with p_100 and coincident duplicate with p_250
    const ovPos = [0, 0.4, 0];
    ovPos[axis] = 100 * 2.0 + 0.65;
    scene.add('overlap_hit', cube, grey, { pos: ovPos, floatingAllowed: true });
    const dupPos = [0, 0.4, 0];
    dupPos[axis] = 250 * 2.0 + 0.4;
    scene.add('dup_hit', cube, grey, { pos: dupPos, floatingAllowed: true });

    const t0 = performance.now();
    const res = lintScene(scene, { checkFraming: false, budgets: { maxParts: 1000 } });
    const dt = performance.now() - t0;
    assert.ok(dt < 2000, `SAP lint axis=${axis} took ${dt.toFixed(1)}ms`);

    const overlaps = res.diagnostics.filter((d) => d.code === 'OBB_INTERPENETRATION');
    assert.equal(overlaps.length, 2, `axis=${axis}: ${JSON.stringify(overlaps)}`);
    assert.equal(overlaps.filter((d) => d.severity === 'hint').length, 1);
    assert.equal(overlaps.filter((d) => d.severity === 'error').length, 1);
  }
});

test('linter: zero-unpacking CompactScatterRecord DataView checks 50k instances & subarray offsets', () => {
  const cube = bevelBox(0.5, 0.5, 0.5, 0);
  const slab = bevelBox(200, 0.2, 200, 0);
  const grey = { color: '#788070' };

  const count = 50_000;
  const positions = new Float32Array(count * 3);
  const scales = new Float32Array(count);
  const rotY = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    positions[i * 3] = ((i % 200) - 100) * 0.9;
    positions[i * 3 + 1] = 0.25; // bottom rests cleanly on y = 0
    positions[i * 3 + 2] = (Math.floor(i / 200) - 125) * 0.75;
    scales[i] = 1.0;
    rotY[i] = (i % 7) * 0.4;
  }
  // Make 4 instances float high above ground
  for (const idx of [10, 1234, 25000, 49995]) {
    positions[idx * 3 + 1] = 2.5;
  }
  const packed = packCompactScatterFlat({ count, positions, scales, rotY });

  const scene = createScene();
  scene.add('ground', slab, grey, { pos: [0, -0.1, 0], isGround: true });
  scene.addScatter('tufts', cube, grey, packed, count);

  const t0 = performance.now();
  const res = lintScene(scene, { checkFraming: false });
  const dt = performance.now() - t0;
  assert.ok(dt < 3000, `Zero-unpacking 50k scatter lint took ${dt.toFixed(1)}ms`);
  const floating = res.diagnostics.filter((d) => d.code === 'FLOATING_GEOMETRY');
  assert.equal(floating.length, 1);
  assert.match(floating[0].message, /4 of 50000 copies of "tufts" float/);

  // Test typed-array view with non-zero byteOffset + NaN detection directly in binary buffer
  const bigBuf = new ArrayBuffer(COMPACT_SCATTER_BYTES * 5);
  const slice = new Uint8Array(bigBuf, COMPACT_SCATTER_BYTES, COMPACT_SCATTER_BYTES * 3);
  const valid3 = new Uint8Array(packCompactScatter([
    { pos: [0, 0.25, 0], scale: 1 },
    { pos: [1, 0.25, 0], scale: 1 },
    { pos: [2, 0.25, 0], scale: 1 },
  ]));
  slice.set(valid3);
  const dv = new DataView(bigBuf, COMPACT_SCATTER_BYTES, COMPACT_SCATTER_BYTES * 3);
  dv.setFloat32(COMPACT_SCATTER_BYTES * 2 + 4, Number.NaN, true); // NaN in record 2

  const nanScene = createScene();
  nanScene.add('ground', slab, grey, { pos: [0, -0.1, 0], isGround: true });
  nanScene.addScatter('offset_layer', cube, grey, slice, 3);
  const nanRes = lintScene(nanScene, { checkFraming: false });
  assert.ok(nanRes.diagnostics.some((d) => d.code === 'NON_FINITE_VALUE' && /record 2/.test(d.message)));
});

// ===========================================================================
// 4. IR: connected-component incremental planPatch & giVolumes passthrough
// ===========================================================================
test('ir: connected-component incremental planPatch reuses unaffected components & catches cross-component conflicts', () => {
  const base = {
    floor: boxEntry(200, 0.2, 200, { pos: [0, -0.1, 0], isGround: true }),
  };
  const constraints = [];
  const pins = {};
  for (let i = 0; i < 40; i++) {
    const x = (i - 20) * 4;
    base[`table_${i}`] = boxEntry(1.2, 0.8, 1.2, { pos: [x, 0.4, 0] });
    base[`lamp_${i}`] = boxEntry(0.2, 0.4, 0.2);
    constraints.push(
      { kind: 'ground', subject: `table_${i}` },
      { kind: 'on', subject: `lamp_${i}`, target: `table_${i}` },
    );
  }
  pins.keepClear = { target: 'table_30', space: 'world', worldPos: [40, 0.4, 0], clearanceRadius: 1.5 };

  const doc = createIR({ base, layout: { constraints }, pins });
  const baseline = solveIR(doc);

  // 1. Edit only table_0's component -> verify unaffected components keep literal object identity from baseline!
  const edited = structuredClone(doc);
  edited.base.table_0.pos = [-80, 0.4, 2.5];
  const inc = solveIRIncremental(doc, edited, baseline, {});
  for (let i = 1; i < 40; i++) {
    assert.strictEqual(inc.solved.resolvedNodes[`table_${i}`], baseline.solved.resolvedNodes[`table_${i}`], `table_${i} should be reused`);
    assert.strictEqual(inc.solved.resolvedNodes[`lamp_${i}`], baseline.solved.resolvedNodes[`lamp_${i}`], `lamp_${i} should be reused`);
  }
  assert.strictEqual(inc.solved.resolvedNodes.floor, baseline.solved.resolvedNodes.floor);
  assert.notStrictEqual(inc.solved.resolvedNodes.table_0, baseline.solved.resolvedNodes.table_0);
  assert.notStrictEqual(inc.solved.resolvedNodes.lamp_0, baseline.solved.resolvedNodes.lamp_0);

  // Full planPatch must match evaluateIR(candidateIR) identically
  const goodPlan = planPatch(doc, { op: 'set_param', target: 'table_0', pos: [-80, 0.4, 2.5] });
  assert.equal(goodPlan.ok, true);
  const fullEval = evaluateIR(goodPlan.candidateIR);
  assert.deepEqual(goodPlan.resolvedScene.resolvedNodes.lamp_0.pos, fullEval.resolvedNodes.lamp_0.pos);
  assert.deepEqual(goodPlan.resolvedScene.conflicts, fullEval.conflicts);

  // 2. Cross-component OBB overlap: move table_0 onto table_10
  const overlapPlan = planPatch(doc, { op: 'set_param', target: 'table_0', pos: [(10 - 20) * 4, 0.4, 0] });
  assert.equal(overlapPlan.ok, false);
  assert.ok(overlapPlan.conflicts.some((c) => c.code === 'OBB_OVERLAP' && c.nodeA === 'table_0' && c.nodeB === 'table_10'));

  // 3. Cross-component pin clearance violation: move table_0 next to pinned table_30 (at x = 40)
  const pinPlan = planPatch(doc, { op: 'set_param', target: 'table_0', pos: [41.2, 0.4, 0] });
  assert.equal(pinPlan.ok, false);
  assert.ok(pinPlan.conflicts.some((c) => c.code === 'PIN_CLEARANCE_VIOLATION' && c.offenderId === 'table_0'));

  // 4. Modifying ground propagates to all ground-constrained components
  const raiseFloor = planPatch(doc, { op: 'set_param', target: 'floor', pos: [0, 1.9, 0] });
  assert.equal(raiseFloor.ok, false); // pinned table_30 stays at y=0.4 while floor rises to y=2.0 -> conflict/unsatisfied
  assert.ok(Math.abs(raiseFloor.resolvedScene.resolvedNodes.table_5.pos[1] - 2.4) < 1e-5, 'table_5 rose with floor');
  assert.ok(Math.abs(raiseFloor.resolvedScene.resolvedNodes.lamp_5.pos[1] - 3.0) < 1e-5, 'lamp_5 rose on table_5');

  // 5. Removing constraint #0 remaps constraintIndex on unaffected pre-existing conflict
  const withBad = createIR({
    base: {
      a: boxEntry(1, 1, 1, { pos: [0, 0.5, 0] }),
      b: boxEntry(1, 1, 1, { pos: [5, 0.5, 0] }),
      c: boxEntry(1, 1, 1, { pos: [10, 0.5, 0] }),
    },
    layout: {
      constraints: [
        { kind: 'facing', subject: 'a', target: 'b' },
        { kind: 'on', subject: 'c', target: 'b' }, // unsatisfied only if pinned away
      ],
    },
    pins: { pinC: { target: 'c', space: 'world', worldPos: [10, 0.5, 0] } },
  });
  const remPlan = planPatch(withBad, { op: 'remove_constraint', index: 0 });
  const remEval = evaluateIR(remPlan.candidateIR);
  assert.equal(remPlan.resolvedScene.conflicts[0].constraintIndex, 0);
  assert.equal(remPlan.resolvedScene.conflicts[0].constraintIndex, remEval.conflicts[0].constraintIndex);
});

test('ir: giVolumes pass through createIR, hashIR, and materializeIRToScene via scene.addGiVolume', () => {
  const volA = { id: 'room_a', min: [-5, 0, -4], max: [5, 3, 4], probeSpacing: 1.0, priority: 1 };
  const volB = { id: 'room_b', min: [5, 0, -4], max: [12, 3, 4], probeSpacing: 2.0 };
  const doc = createIR({
    base: { floor: boxEntry(20, 0.2, 10, { pos: [3, -0.1, 0], isGround: true }) },
    giVolumes: [volA, volB],
  });
  assert.equal(doc.giVolumes.length, 2);
  const docDifferent = createIR({
    base: doc.base,
    giVolumes: [{ ...volA, probeSpacing: 0.5 }, volB],
  });
  assert.notEqual(hashIR(doc), hashIR(docDifferent));

  const scene = materializeIRToScene(doc);
  assert.equal(scene.giVolumes.length, 2);
  assert.equal(scene.giVolumes[0].id, 'room_a');
  assert.deepEqual(scene.giVolumes[0].min, [-5, 0, -4]);
  assert.deepEqual(scene.giVolumes[0].max, [5, 3, 4]);
  assert.equal(scene.giVolumes[0].probeSpacing, 1.0);
  assert.equal(scene.giVolumes[1].id, 'room_b');

  // Invalid giVolumes are rejected loudly
  assert.throws(() => createIR({ base: {}, giVolumes: 'nope' }), /IR_INVALID_GI_VOLUMES/);
  assert.throws(() => createIR({ base: {}, giVolumes: [{ id: 'bad', min: [2, 0, 0], max: [1, 3, 3] }] }), /IR_INVALID_GI_VOLUMES/);
  assert.throws(() => createIR({ base: {}, giVolumes: [{ id: 'nan', min: [NaN, 0, 0], max: [1, 3, 3] }] }), /NON_FINITE_VALUE/);
});

// ===========================================================================
// 5. MCP 2025-11-25: version negotiation, outputSchema, annotations, atomic PNG,
//    omittedFeatures, webgpuRenderer callback, gelatin_step_sim, gelatin_check_walkability
// ===========================================================================
test('mcp: protocol version negotiation, annotations, and outputSchema on every tool', async () => {
  // Default version is 2025-11-25
  const initDefault = await handleMcpRequest(rpc('initialize', {}));
  assert.equal(initDefault.result.protocolVersion, '2025-11-25');

  // Every supported version is echoed back verbatim
  for (const ver of ['2024-11-05', '2025-03-26', '2025-06-18', '2025-11-25', '2026-07-28']) {
    const res = await handleMcpRequest(rpc('initialize', { protocolVersion: ver }));
    assert.equal(res.result.protocolVersion, ver, `should negotiate ${ver}`);
  }

  // Unsupported version falls back to 2025-11-25
  const initUnknown = await handleMcpRequest(rpc('initialize', { protocolVersion: '2099-01-01' }));
  assert.equal(initUnknown.result.protocolVersion, '2025-11-25');

  // Every tool in tools/list has valid annotations + outputSchema + strict inputSchema
  const { tools } = (await handleMcpRequest(rpc('tools/list'))).result;
  assert.equal(tools.length, 7);
  for (const tool of tools) {
    assert.equal(tool.inputSchema.additionalProperties, false, `${tool.name} inputSchema`);
    assert.equal(tool.outputSchema?.type, 'object', `${tool.name} outputSchema.type`);
    assert.ok(tool.outputSchema?.properties && Object.keys(tool.outputSchema.properties).length > 0, `${tool.name} outputSchema.properties`);
    assert.equal(typeof tool.annotations?.title, 'string', `${tool.name} annotations.title`);
    for (const hint of ['readOnlyHint', 'destructiveHint', 'idempotentHint', 'openWorldHint']) {
      assert.equal(typeof tool.annotations?.[hint], 'boolean', `${tool.name} annotations.${hint}`);
    }
  }
  assert.equal(MCP_TOOLS.length, 7);

  // Capabilities reflects protocol versions
  const caps = (await callTool('gelatin_capabilities')).result.structuredContent;
  assert.equal(caps.protocolVersion, '2025-11-25');
  assert.ok(caps.supportedProtocolVersions.includes('2026-07-28'));
});

test('mcp: gelatin_render_still software omittedFeatures, atomic PNG writes, and WebGPU callback/error paths', async (t) => {
  const root = tempDir(t);
  const cube = bevelBox(1, 1, 1, 0);
  const richScene = createScene({ preset: 'outdoor', hdri: 'studio.hdr', bloomStrength: 0.4, shadowStrength: 0.9 });
  richScene.add('hero', cube, { color: '#8899aa', normalTexture: { url: 'n.png' }, anisotropy: 0.6 }, { pos: [0, 0.5, 0] });
  richScene.addLight({ type: 'point', pos: [2, 3, 2], color: '#ffffff', intensity: 10 });

  // 1. Software render reports backend: 'software' and omittedFeatures derived from BACKEND_SUPPORT
  const swAns = await callTool('gelatin_render_still', {
    scene: richScene,
    width: 48,
    height: 36,
    outPath: 'out/sw.png',
  }, { root });
  assert.equal(swAns.result.isError, false);
  const swData = swAns.result.structuredContent;
  assert.equal(swData.backend, 'software');
  for (const feat of ['bloomStrength', 'hdri', 'lights', 'normalTexture', 'anisotropy', 'shadowStrength']) {
    assert.ok(swData.omittedFeatures.includes(feat), `expected ${feat} in omittedFeatures: ${JSON.stringify(swData.omittedFeatures)}`);
  }
  // Atomic PNG write: target exists, valid PNG header, zero leftover .tmp files
  const outDir = path.join(root, 'out');
  assert.deepEqual(fs.readdirSync(outDir), ['sw.png']);
  assert.deepEqual(fs.readFileSync(swData.savedPath).subarray(0, 4), Buffer.from([0x89, 0x50, 0x4e, 0x47]));

  // Minimal flat scene with all WebGPU-only env effects off -> empty omittedFeatures
  const flatEnv = { preset: 'studio', bloomStrength: 0, vignette: 0, shadowStrength: 0, ssaoStrength: 0, ssgiStrength: 0, ssrStrength: 0, cloudCoverage: 0 };
  const flatScene = createScene(flatEnv);
  flatScene.add('plain', cube, { color: '#808080' }, { pos: [0, 0.5, 0] });
  const flatAns = await callTool('gelatin_render_still', { scene: flatScene, width: 32, height: 24 });
  assert.deepEqual(flatAns.result.structuredContent.omittedFeatures, []);

  // 2. WebGPU backend via injected webgpuRenderer callback (no Chrome launched!)
  let receivedCall = null;
  const fakeRgba = new Uint8Array(32 * 24 * 4).fill(200);
  const fakePng = encodePNG(fakeRgba, 32, 24);
  const webgpuRenderer = async (opts) => {
    receivedCall = opts;
    return { png: fakePng, width: 32, height: 24, stats: { backend: 'webgpu', drawCalls: 1 } };
  };
  const gpuAns = await callTool('gelatin_render_still', {
    scene: flatScene,
    backend: 'webgpu',
    width: 32,
    height: 24,
    outPath: 'out/gpu.png',
    includeBase64: true,
  }, { root, webgpuRenderer });
  assert.equal(gpuAns.result.isError, false);
  const gpuData = gpuAns.result.structuredContent;
  assert.equal(gpuData.backend, 'webgpu');
  assert.deepEqual(gpuData.omittedFeatures, []);
  assert.equal(gpuData.pngBytes, fakePng.byteLength);
  assert.equal(receivedCall.width, 32);
  assert.equal(gpuAns.result.content[1].mimeType, 'image/png');
  assert.deepEqual(fs.readFileSync(gpuData.savedPath), Buffer.from(fakePng));
  assert.deepEqual(fs.readdirSync(outDir).sort(), ['gpu.png', 'sw.png']);

  // Also works over stdio startMcpServer with webgpuRenderer option
  const input = new PassThrough();
  const output = new PassThrough();
  const srv = startMcpServer({ input, output, root, webgpuRenderer });
  input.end(`${JSON.stringify(rpc('tools/call', {
    name: 'gelatin_render_still',
    arguments: { ir: { base: { a: boxEntry(1, 1, 1) } }, backend: 'webgpu', width: 32, height: 24 },
  }, 99))}\n`);
  await new Promise((r) => input.once('end', () => setImmediate(r)));
  await srv.flush();
  srv.stop();
  const stdioResp = JSON.parse(output.read().toString('utf8').trim());
  assert.equal(stdioResp.id, 99);
  assert.equal(stdioResp.result.structuredContent.backend, 'webgpu');

  // 3. WebGPU backend without callback under node --test refuses cleanly without launching Chrome
  const noChromeAns = await callTool('gelatin_render_still', {
    scene: flatScene,
    backend: 'webgpu',
    width: 32,
    height: 24,
  });
  assert.equal(noChromeAns.result.isError, true);
  assert.match(noChromeAns.result.structuredContent.error, /webgpuRenderer|software/i);
});

test('mcp: gelatin_step_sim runs deterministic SpatialWorld + character + bodies + triggers', async () => {
  const ir = {
    base: {
      floor: boxEntry(30, 0.4, 30, { pos: [0, -0.2, 0], isGround: true }),
      wall: boxEntry(0.5, 3, 6, { pos: [3, 1.5, 0] }),
    },
  };
  const args = {
    ir,
    steps: 60,
    fixedDt: 1 / 60,
    character: { id: 'player', pos: [0, 0.2, 0], radius: 0.35, height: 1.8 },
    wishVel: [3.0, 0, 0],
    bodies: [
      { id: 'mover', type: 'kinematic', shape: 'box', pos: [0, 1, 5], halfExtents: [0.5, 0.5, 0.5], linVel: [2, 0, 0] },
    ],
    triggers: [
      { id: 'zone', shape: 'box', pos: [1.5, 1, 0], halfExtents: [0.6, 1.5, 1.5] },
    ],
    actions: [
      { atTick: 30, bodyId: 'mover', linVel: [0, 0, 0] },
    ],
  };

  const ans1 = await callTool('gelatin_step_sim', args);
  const ans2 = await callTool('gelatin_step_sim', args);
  assert.equal(ans1.result.isError, false, JSON.stringify(ans1));
  const data1 = ans1.result.structuredContent;
  const data2 = ans2.result.structuredContent;

  // Deterministic across runs
  assert.deepEqual(data1, data2);
  assert.equal(data1.ticks, 60);
  assert.ok(Math.abs(data1.elapsedSeconds - 1.0) < 1e-5);
  assert.equal(data1.character.grounded, true);
  // Character should stop before the wall at x = 3 - 0.25 (half-wall) - 0.35 (radius) = 2.4
  assert.ok(data1.character.position[0] > 1.8 && data1.character.position[0] < 2.55, `char x=${data1.character.position[0]}`);
  assert.ok(data1.character.hitBodies.includes('wall'), `expected wall hit: ${JSON.stringify(data1.character.hitBodies)}`);
  // Character crossed trigger zone at x = 1.5
  assert.ok(data1.triggerEvents.some((ev) => ev.triggerId === 'zone' && ev.type === 'enter'));
  // Kinematic mover moved for 30 ticks (0.5s) at 2 m/s -> x = 1.0
  const mover = data1.bodies.find((b) => b.id === 'mover');
  assert.ok(mover && Math.abs(mover.pos[0] - 1.0) < 0.05, `mover pos=${JSON.stringify(mover?.pos)}`);

  // Excessive steps refused cleanly
  const tooMany = await callTool('gelatin_step_sim', { ir, seconds: 30, fixedDt: 0.005 });
  assert.equal(tooMany.result?.isError, true);
  assert.equal(tooMany.result?._meta?.sandboxCode, 'WORK_LIMIT_EXCEEDED');
});

test('mcp: gelatin_check_walkability validates args and wires cleanly to sim.verifyWalkability', async () => {
  const ir = {
    base: {
      floor: boxEntry(20, 0.4, 20, { pos: [0, -0.2, 0], isGround: true }),
      wall: boxEntry(0.4, 3, 12, { pos: [3, 1.5, 0] }),
    },
  };
  // Missing from/to/waypoints -> INVALID_PARAMS
  const bad = await callTool('gelatin_check_walkability', { ir });
  assert.equal(bad.result?.isError, true);
  assert.equal(bad.result?._meta?.sandboxCode, 'INVALID_PARAMS');

  const sim = await import('../src/sim/index.mjs');
  if (typeof sim.verifyWalkability === 'function') {
    // End-to-end walkable path (no obstacle between [-2,0,0] and [1,0,0])
    const clear = await callTool('gelatin_check_walkability', {
      ir,
      from: [-2, 0, 0],
      to: [1, 0, 0],
      speed: 4,
      maxSeconds: 5,
    });
    assert.equal(clear.result.isError, false, JSON.stringify(clear));
    const cd = clear.result.structuredContent;
    assert.equal(cd.ok, true);
    assert.equal(cd.reached, true);
    assert.equal(cd.stuckAt, null);
    assert.ok(Array.isArray(cd.pathSamples) && cd.pathSamples.length > 0);
    assert.equal(cd.waypointsReached, cd.totalWaypoints);

    // Blocked by solid wall at x = 3
    const blocked = await callTool('gelatin_check_walkability', {
      ir,
      from: [0, 0, 0],
      to: [6, 0, 0],
      speed: 4,
      maxSeconds: 5,
    });
    assert.equal(blocked.result.isError, false);
    const bd = blocked.result.structuredContent;
    assert.equal(bd.ok, false);
    assert.equal(bd.reached, false);
    assert.ok(Array.isArray(bd.blockingObjectIds) && bd.blockingObjectIds.includes('wall'));
  } else {
    // Graceful actionable error until sim.verifyWalkability lands
    const pending = await callTool('gelatin_check_walkability', { ir, from: [0, 0, 0], to: [1, 0, 0] });
    assert.equal(pending.result.isError, true);
    assert.match(pending.result.structuredContent.error, /verifyWalkability/);
  }
});
