// Phase-0 Core, IR, and Software CPU Deformation behavioral tests (zero string-grep-only shortcuts).
// Covers: NOTICE audit & wording (D1/D2), sampleKeyed & canonicalBinaryHash + @gelatin/engine/core public exports,
// generic IR registerGenerator (single + multi-object skinned bundle + extended raw), and renderSoftware/SoftwareRenderer
// uncapped dense/CSR morph targets (incl. 0.33 mm 9th target) + 4-weight & 12-joint variable-weight CSR skinning.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import * as corePublic from '@gelatin/engine/core';
import * as irPublic from '../src/ir/public.mjs';
import { createScene, mat4 } from '../src/core/index.mjs';
import { bevelBox } from '../src/geom/index.mjs';
import { BACKEND_SUPPORT } from '../src/viewer/fallback.mjs';
import { renderSoftware, SoftwareRenderer } from '../src/viewer/software.mjs';

const ROOT = path.resolve(import.meta.dirname, '..');

// ============================================================================
// 1. NOTICE Audit (D1/D2): Category Distinction & Hash/PRNG Attributions
// ============================================================================
test('1. NOTICE distinguishes algorithm/format-compatible vs clean-room sections and attributes all 4 hash/PRNG algorithms accurately', () => {
  const notice = fs.readFileSync(path.join(ROOT, 'NOTICE'), 'utf8');

  // Must not contain the old contradictory wording ("clean-room ... derived from")
  assert.doesNotMatch(notice, /clean-room[\s\S]{0,80}derived from/i, 'NOTICE must not conflate clean-room with derived-from');
  assert.match(notice, /\(a\)\s+Algorithm- and Format-Compatible Implementations/i);
  assert.match(notice, /\(b\)\s+Clean-Room Implementations/i);

  // Verify Section 7 attributes all published hash/PRNG/CRC algorithms bidirectionally across ALL src/ & bench/ files!
  for (const label of ['FNV-1a', 'Mulberry32', 'cyrb53', 'MurmurHash3', 'lowbias32', 'CRC-32', 'xxHash32', 'PCG32', 'Chris Wellons', 'hash-prospector']) {
    assert.ok(notice.includes(label), `NOTICE must attribute ${label}`);
  }
  const walkMjs = (dir, out = []) => {
    for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, ent.name);
      if (ent.isDirectory()) walkMjs(full, out);
      else if (ent.name.endsWith('.mjs')) out.push(path.relative(ROOT, full).replace(/\\/g, '/'));
    }
    return out;
  };
  const allCodeFiles = [...walkMjs(path.join(ROOT, 'src')), ...walkMjs(path.join(ROOT, 'bench'))];
  const constantGroups = [
    { name: 'FNV-1a', re: /\b(?:2166136261|0x811c9dc5|16777619|0x01000193)u?\b/i },
    { name: 'Mulberry32', re: /\b0x6d2b79f5u?\b/i },
    { name: 'MurmurHash3 fmix32', re: /\b(?:2246822507|0x85ebca6b|3266489909|0xc2b2ae35|0x27d4eb2f)u?\b/i },
    { name: 'lowbias32', re: /\b(?:0x7feb352d|0x846ca68b)u?\b/i },
    { name: 'CRC-32', re: /\b0xedb88320u?\b/i },
    { name: 'xxHash32', re: /\b(?:0x9e3779b1|2654435761|0x85ebca77|0xc2b2ae3d)u?\b/i },
    { name: 'PCG32', re: /\b(?:747796405|2891336453|277803737)u?\b/i },
  ];
  // Extract the Published Hash section so we verify every file using a constant is listed AND every listed file uses it.
  const hashStart = notice.search(/^\d+\.\s+Published Hash/m);
  const hashEnd = notice.search(/^\d+\.\s+Subsurface/m);
  assert.ok(hashStart >= 0 && hashEnd > hashStart, 'NOTICE must contain Published Hash section before Subsurface section');
  const sec7 = notice.slice(hashStart, hashEnd);
  const unattributed = [];
  for (const rel of allCodeFiles) {
    const src = fs.readFileSync(path.join(ROOT, rel), 'utf8');
    for (const grp of constantGroups) {
      if (grp.re.test(src) && !sec7.includes(`\`${rel}\``)) {
        unattributed.push(`${rel} uses ${grp.name} constant but is missing from NOTICE Section 7`);
      }
    }
  }
  assert.deepEqual(unattributed, [], `Every file containing hash/PRNG/CRC constants must be attributed in NOTICE:\n${unattributed.join('\n')}`);
  // Reverse direction: every file path cited in Section 7 must exist and actually contain at least one audited constant.
  const citedPaths = [...new Set([...sec7.matchAll(/`((?:src|bench)\/[^`]+\.mjs)`/g)].map((m) => m[1]))];
  assert.ok(citedPaths.length >= 15, `expected >= 15 attributed files in NOTICE Section 7, got ${citedPaths.length}`);
  for (const rel of citedPaths) {
    const full = path.join(ROOT, rel);
    assert.ok(fs.existsSync(full), `NOTICE Section 7 cites missing file ${rel}`);
    const src = fs.readFileSync(full, 'utf8');
    assert.ok(constantGroups.some((g) => g.re.test(src)), `NOTICE Section 7 cites ${rel} but no hash/PRNG/CRC constant found`);
  }
});

// ============================================================================
// 2. Core Hashing & Public @gelatin/engine/core Exports
// ============================================================================
test('2. @gelatin/engine/core exports hashing helpers; sampleKeyed is order-independent; canonicalBinaryHash handles views/offsets', () => {
  for (const fn of ['canonicalJsonHash', 'canonicalBinaryHash', 'hashString', 'hashKeyId', 'stableStringify', 'sampleKeyed', 'sampleKeyedPrehashed']) {
    assert.equal(typeof corePublic[fn], 'function', `@gelatin/engine/core exports ${fn}`);
  }
  assert.equal(corePublic.SAMPLE_KEYED_STREAM, 2);

  const { sampleKeyed, sampleKeyedPrehashed, hashKeyId, canonicalBinaryHash, canonicalJsonHash, hashString, stableStringify } = corePublic;

  // Known-answer test vectors (GE-009 / GE-099): bit-exact regression lock across Node/browsers/versions.
  assert.equal(sampleKeyed(42, 'scatter', 'tree_07', 0), 0.7140580944251269);
  assert.equal(sampleKeyed(42, 'scatter', 'tree_07', 1), 0.15384344989433885);
  assert.equal(sampleKeyed('gelatin-v1', 'pores', 'cheek_L', 3), 0.19773830217309296);
  assert.equal(sampleKeyed(42, 'texel', 123456, 0), 0.3840661100111902);
  assert.equal(hashKeyId('pores'), 3845324782);
  assert.equal(hashKeyId(123456), 3173061056);
  assert.equal(sampleKeyed(42, hashKeyId('pores'), 123456, 2), 0.013412964530289173);
  assert.equal(sampleKeyedPrehashed(42, hashKeyId('pores'), 123456, 2), 0.013412964530289173);
  assert.notEqual(sampleKeyed(42, 'texel', -1, 0), sampleKeyed(42, 'texel', 0xffffffff, 0), 'negative i32 must never collide with u32');
  assert.notEqual(hashKeyId(-1), hashKeyId(0xffffffff), 'hashKeyId(-1) must not collide with hashKeyId(0xffffffff)');

  // sampleKeyed: deterministic, [0, 1), order-independent, prefix-separator safe
  const a1 = sampleKeyed(42, 'scatter', 'tree_07', 0);
  const b1 = sampleKeyed(42, 'scatter', 'tree_07', 1);
  const c1 = sampleKeyed(42, 'material', 'bark', 2);
  // Reverse evaluation order produces bit-identical results
  const c2 = sampleKeyed(42, 'material', 'bark', 2);
  const b2 = sampleKeyed(42, 'scatter', 'tree_07', 1);
  const a2 = sampleKeyed(42, 'scatter', 'tree_07', 0);
  assert.equal(a1, a2);
  assert.equal(b1, b2);
  assert.equal(c1, c2);
  for (const v of [a1, b1, c1]) {
    assert.ok(typeof v === 'number' && v >= 0 && v < 1, `sampleKeyed value ${v} in [0, 1)`);
  }
  assert.notEqual(a1, b1, 'distinct component indices produce distinct samples');
  assert.notEqual(sampleKeyed(42, 'ab', 'c'), sampleKeyed(42, 'a', 'bc'), 'field separator prevents concatenation collision');
  assert.notEqual(sampleKeyed(42, 'x', 'y'), sampleKeyed(43, 'x', 'y'), 'distinct seeds produce distinct samples');
  assert.throws(() => sampleKeyed(42, 'x', 'y', NaN), TypeError);
  assert.throws(() => sampleKeyed(42, 'x', 'y', Infinity), TypeError);

  // Distribution sanity over 1000 components (mean ~0.5, no clustering)
  let sum = 0;
  const seen = new Set();
  for (let i = 0; i < 1000; i++) {
    const v = sampleKeyed('seed-dist', 'prop', 'item', i);
    assert.ok(v >= 0 && v < 1);
    sum += v;
    seen.add(v);
  }
  assert.equal(seen.size, 1000, '1000 unique components yield 1000 unique samples');
  assert.ok(Math.abs(sum / 1000 - 0.5) < 0.05, `sampleKeyed mean ${(sum / 1000).toFixed(4)} near 0.5`);

  // canonicalBinaryHash: Uint8Array, ArrayBuffer, typed view with non-zero byteOffset
  const raw = new Uint8Array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
  const slice = raw.subarray(4, 8); // [4, 5, 6, 7]
  const exact = new Uint8Array([4, 5, 6, 7]);
  const f32 = new Float32Array(raw.buffer, 4, 1); // same 4 bytes at offset 4
  const hExact = canonicalBinaryHash(exact);
  assert.match(hExact, /^g4b:[0-9a-f]{16}$/);
  assert.equal(canonicalBinaryHash(slice), hExact, 'respects Uint8Array subarray byteOffset/byteLength');
  assert.equal(canonicalBinaryHash(f32), hExact, 'respects Float32Array view byteOffset/byteLength');
  assert.equal(canonicalBinaryHash(exact.buffer), hExact, 'accepts ArrayBuffer directly');
  const flipped = new Uint8Array([4, 5, 6, 6]);
  assert.notEqual(canonicalBinaryHash(flipped), hExact, '1-bit change flips hash');
  assert.match(canonicalBinaryHash(new Uint8Array(0)), /^g4b:[0-9a-f]{16}$/);
  assert.throws(() => canonicalBinaryHash('not-bytes'), TypeError);

  // canonicalJsonHash + hashString + stableStringify sanity
  assert.equal(canonicalJsonHash({ b: 2, a: 1 }), canonicalJsonHash({ a: 1, b: 2 }));
  assert.equal(hashString('gelatin'), hashString('gelatin'));
  assert.equal(stableStringify({ b: 2, a: 1 }), '{"a":1,"b":2}');
});

// ============================================================================
// 3. Generic IR registerGenerator (Multi-Object Skinned Bundle + Extended raw)
// ============================================================================
test('3. @gelatin/engine/ir registerGenerator supports multi-object skinned bundles, extended raw, and clean unregister', () => {
  const {
    createIR, evaluateIR, materializeIRToScene,
    registerGenerator, unregisterGenerator, hasGenerator,
  } = irPublic;

  // Unregistered custom generator throws IR_UNKNOWN_GENERATOR with hint naming registerGenerator
  assert.equal(hasGenerator('customRigBundle'), false);
  const unknownIr = createIR({
    base: { x: { generator: 'customRigBundle', version: '1.0.0', params: { height: 2 } } },
  });
  const badEval = evaluateIR(unknownIr);
  const badConflict = badEval.conflicts.find((c) => c.code === 'IR_UNKNOWN_GENERATOR');
  assert.ok(badConflict, 'unregistered generator yields IR_UNKNOWN_GENERATOR conflict');
  assert.match(badConflict.fixHint, /registerGenerator/, 'fixHint names registerGenerator');

  // Cannot overwrite built-in generator
  assert.throws(() => registerGenerator('bevelBox', { build: () => bevelBox(1, 1, 1, 0) }), /built-in/i);

  // Register a generic multi-object + shared-skeleton bundle generator
  const sharedSkeleton = {
    id: 'rig_skel',
    jointMatrices: new Float32Array(32).fill(0),
  };
  sharedSkeleton.jointMatrices[0] = sharedSkeleton.jointMatrices[5] = sharedSkeleton.jointMatrices[10] = sharedSkeleton.jointMatrices[15] = 1;
  sharedSkeleton.jointMatrices[16] = sharedSkeleton.jointMatrices[21] = sharedSkeleton.jointMatrices[26] = sharedSkeleton.jointMatrices[31] = 1;

  registerGenerator('customRigBundle', {
    keys: ['height', 'capOffset'],
    build: ({ height = 1, capOffset = 0.75 }) => {
      const bodyMesh = bevelBox(0.5, height, 0.5, 0);
      const vc = bodyMesh.positions.length / 3;
      bodyMesh.joints = new Uint16Array(vc * 4);
      bodyMesh.weights = new Float32Array(vc * 4);
      for (let i = 0; i < vc; i++) bodyMesh.weights[i * 4] = 1;
      bodyMesh.morphTargets = [{ positions: new Float32Array(vc * 3) }];

      const capMesh = bevelBox(0.3, 0.2, 0.3, 0);
      return {
        objects: [
          {
            idSuffix: 'body',
            mesh: bodyMesh,
            material: { color: [0.8, 0.2, 0.2] },
            skeleton: sharedSkeleton,
            morphWeights: [0.4],
          },
          {
            idSuffix: 'cap',
            mesh: capMesh,
            material: { color: [0.2, 0.4, 0.9] },
            skeleton: sharedSkeleton,
            transform: { pos: [0, capOffset, 0] },
          },
        ],
      };
    },
  });

  try {
    assert.equal(hasGenerator('customRigBundle'), true);
    assert.equal(hasGenerator('CUSTOMRIGBUNDLE'), true);

    const ir = createIR({
      base: {
        floor: { generator: 'plane', version: '1.0.0', params: { width: 10, depth: 10 }, isGround: true },
        actor: { generator: 'customRigBundle', version: '1.0.0', params: { height: 1.0, capOffset: 0.8 }, pos: [1, 0, 0] },
      },
      layout: {
        constraints: [{ kind: 'on', subject: 'actor', target: 'floor' }],
      },
    });
    const ev = evaluateIR(ir);
    assert.equal(ev.conflicts.filter((c) => c.severity === 'error').length, 0, `unexpected conflicts: ${JSON.stringify(ev.conflicts)}`);
    // Union bounds: body [-0.5..+0.5], cap [0.7..0.9] -> bottom is -0.5, so rest_on floor places actor at y = +0.5
    assert.ok(Math.abs(ev.resolvedNodes.actor.pos[1] - 0.5) < 1e-4, `rest_on used bundle union bounds (y=${ev.resolvedNodes.actor.pos[1]})`);

    const scene = materializeIRToScene(ir);
    assert.equal(scene.skins.length, 1, 'shared skeleton deduplicated to 1 scene.skins entry');
    const bodyObj = scene.objects.find((o) => o.id === 'actor_body');
    const capObj = scene.objects.find((o) => o.id === 'actor_cap');
    assert.ok(bodyObj && capObj, 'bundle materialized both actor_body and actor_cap');
    assert.equal(bodyObj.skinIndex, 0);
    assert.equal(capObj.skinIndex, 0);
    assert.ok(Math.abs(bodyObj.morphWeights[0] - 0.4) < 1e-6);
    assert.equal(bodyObj.bundleParentId, 'actor');
    // Cap world position = actor [1, 0.5, 0] + local [0, 0.8, 0] = [1, 1.3, 0]
    assert.ok(Math.abs(capObj.transform.pos[0] - 1.0) < 1e-4);
    assert.ok(Math.abs(capObj.transform.pos[1] - 1.3) < 1e-4);

    // Extended `raw` IR generator preserves skinning, CSR, morphTargets, tangents, groups
    const rawIr = createIR({
      base: {
        quad: {
          generator: 'raw',
          version: '1.0.0',
          params: {
            positions: [-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0],
            indices: [0, 1, 2, 0, 2, 3],
            skinIndices: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            skinWeights: [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
            tangents: [1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1],
            morphTargets: [{ name: 'lift', positions: [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1] }],
            groups: [{ start: 0, count: 6, materialIndex: 0 }],
            skinOffsets: [0, 1, 2, 3, 4],
            skinJointIds: [0, 0, 0, 0],
            skinJointWeights: [1, 1, 1, 1],
          },
        },
      },
    });
    const rawScene = materializeIRToScene(rawIr);
    const qMesh = rawScene.objects[0].mesh;
    assert.equal(qMesh.joints.length, 16);
    assert.equal(qMesh.weights.length, 16);
    assert.equal(qMesh.tangents.length, 16);
    assert.equal(qMesh.morphTargets.length, 1);
    assert.equal(qMesh.groups.length, 1);
    assert.equal(qMesh.skinOffsets.length, 5);
    assert.equal(qMesh.skinJointIds.length, 4);
    assert.equal(qMesh.skinJointWeights.length, 4);
  } finally {
    assert.equal(unregisterGenerator('customRigBundle'), true);
    assert.equal(unregisterGenerator('customRigBundle'), false);
    assert.equal(hasGenerator('customRigBundle'), false);
  }
});

// ============================================================================
// 4. PR 0.3D — Software CPU Morph (0.33 mm 9th Target Dense & CSR) + 12-Joint CSR Skinning
// ============================================================================
function makeUnitQuad() {
  return {
    positions: new Float32Array([-0.5, -0.5, 0, 0.5, -0.5, 0, 0.5, 0.5, 0, -0.5, 0.5, 0]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]),
    uvs: new Float32Array([0, 1, 1, 1, 1, 0, 0, 0]),
    indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
  };
}

function makeTranslationMat(tx, ty, tz) {
  const m = mat4.identity(new Float32Array(16));
  m[12] = tx; m[13] = ty; m[14] = tz;
  return m;
}

test('4. renderSoftware & SoftwareRenderer evaluate 0.33 mm 9th morph target (dense & sparse CSR), 12-joint CSR skinning, and rotated normals', async () => {
  assert.equal(BACKEND_SUPPORT.skinning[1], true, 'BACKEND_SUPPORT.skinning[software] is true');
  assert.equal(BACKEND_SUPPORT.morphWeights[1], true, 'BACKEND_SUPPORT.morphWeights[software] is true');

  const cam = { eye: [0, 0, 4], target: [0, 0, 0], fovDeg: 45, near: 0.1, far: 20 };
  const W = 64, H = 64;
  const centerIdx = 32 * W + 32;

  // 4a. Dense 9th morph target (index 8) pushing +0.00033 m (+0.33 mm) toward camera
  {
    const baseScene = createScene('studio');
    const baseMesh = makeUnitQuad();
    const denseTargets = Array.from({ length: 10 }, (_, t) => {
      const d = new Float32Array(12);
      if (t === 8) for (let v = 0; v < 4; v++) d[v * 3 + 2] = 0.00033; // 0.33 mm along +Z
      return { positions: d };
    });
    baseMesh.morphTargets = denseTargets;
    baseScene.add('quad', baseMesh, { color: [0.9, 0.2, 0.2], unlit: true }, { morphWeights: new Float32Array(10) });

    const rest = renderSoftware(baseScene, cam, { width: W, height: H });
    const restDepth = rest.depth[centerIdx];
    assert.ok(Math.abs(restDepth - 4.0) < 1e-4, `rest depth=${restDepth}`);

    baseScene.objects[0].morphWeights[8] = 1.0;
    const morphed = renderSoftware(baseScene, cam, { width: W, height: H });
    const deltaDepth = restDepth - morphed.depth[centerIdx];
    assert.ok(
      Math.abs(deltaDepth - 0.00033) < 1e-5,
      `dense 9th morph target moved surface by ${(deltaDepth * 1000).toFixed(4)} mm (expected 0.3300 mm)`,
    );
  }

  // 4b. Sparse CSR 9th morph target (index 8) + 12-joint variable-weight CSR skinning combined!
  {
    const mesh = makeUnitQuad();
    // Sparse CSR morph: each of 4 verts has 1 nonzero entry targeting morph index 8 (+0.00033 m in Z)
    mesh.morphOffsets = new Uint32Array([0, 1, 2, 3, 4]);
    mesh.morphTargetIds = new Uint32Array([8, 8, 8, 8]);
    mesh.morphPosDeltas = new Float32Array([0, 0, 0.00033, 0, 0, 0.00033, 0, 0, 0.00033, 0, 0, 0.00033]);

    // 12-joint CSR skinning: every vertex blends ALL 12 joints (weight 1/12 each)
    // Joint j translates X by (j * 0.1) m -> average X shift = (0 + 0.1 + ... + 1.1) / 12 = 0.55 m!
    const J = 12;
    const jointMatrices = new Float32Array(J * 16);
    for (let j = 0; j < J; j++) jointMatrices.set(makeTranslationMat(j * 0.1, 0, 0), j * 16);
    mesh.skinOffsets = new Uint32Array([0, 12, 24, 36, 48]);
    mesh.skinJointIds = new Uint32Array(48);
    mesh.skinJointWeights = new Float32Array(48).fill(1 / J);
    for (let v = 0; v < 4; v++) for (let j = 0; j < J; j++) mesh.skinJointIds[v * 12 + j] = j;

    const sc = createScene('studio');
    const skinIndex = sc.addSkin({ id: 'csr12', jointMatrices });
    const weights = new Float32Array(10);
    weights[8] = 1.0;
    sc.add('csr_quad', mesh, { color: [0.2, 0.8, 0.3], unlit: true }, { skinIndex, morphWeights: weights });

    const out = renderSoftware(sc, cam, { width: W, height: H });
    const pid = sc.objects[0].pickId;

    // Verify 12-joint CSR skinning shifted quad centroid right by +0.55 m in world X!
    // At z = 4 - 0.00033, fovDeg = 45, halfW = z * tan(22.5 deg) = 1.65685 m -> +0.55 m is +0.33195 NDC -> x ~= 42.6 px!
    let sumX = 0, cnt = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        if (out.pickIds[y * W + x] === pid) { sumX += x + 0.5; cnt++; }
      }
    }
    assert.ok(cnt > 50, `deformed CSR quad rendered ${cnt} pixels`);
    const meanX = sumX / cnt;
    const expectedX = (0.5 + (0.55 / (4.0 * Math.tan(Math.PI / 8))) * 0.5) * W;
    assert.ok(Math.abs(meanX - expectedX) < 1.0, `12-joint CSR centroid X=${meanX.toFixed(2)} matches analytical ${expectedX.toFixed(2)}`);

    // Verify 0.33 mm CSR 9th morph depth at the shifted center pixel
    const shiftedCenterIdx = 32 * W + Math.round(expectedX);
    assert.equal(out.pickIds[shiftedCenterIdx], pid);
    const deltaDepth = 4.0 - out.depth[shiftedCenterIdx];
    assert.ok(
      Math.abs(deltaDepth - 0.00033) < 1e-5,
      `CSR 9th morph target shifted depth by ${(deltaDepth * 1000).toFixed(4)} mm (expected 0.3300 mm)`,
    );

    // SoftwareRenderer class path reports capabilities().skinning === true and emits 0 skinning/morph warnings
    const warns = [];
    const origWarn = console.warn;
    console.warn = (...a) => warns.push(a.join(' '));
    try {
      const r = new SoftwareRenderer();
      await r.init();
      assert.equal(r.capabilities().skinning, true);
      r.setScene(sc);
      r.render(cam, 0);
      assert.ok(r.frame.pickIds[shiftedCenterIdx] === pid || r.frame.stats.pixelsShaded > 0);
      r.dispose();
    } finally {
      console.warn = origWarn;
    }
    assert.equal(warns.some((w) => /skinning|morphWeights/.test(w)), false, `no skinning/morph warnings on software: ${warns.join('; ')}`);
  }

  // 4c. 4-weight bone rotation transforms surface normals accurately (45 deg around Y -> normal [0.707, 0, 0.707])
  {
    const mesh = makeUnitQuad();
    mesh.joints = new Uint16Array(16);
    mesh.weights = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);
    const rotY45 = mat4.fromTRS([0, 0, 0], [0, Math.PI / 4, 0], [1, 1, 1]);
    const sc = createScene('studio');
    const skinIndex = sc.addSkin({ id: 'rot', jointMatrices: rotY45 });
    sc.add('rot_quad', mesh, { color: [0.5, 0.5, 0.5] }, { skinIndex });
    const out = renderSoftware(sc, cam, { width: W, height: H });
    const nx = out.normals[centerIdx * 3], ny = out.normals[centerIdx * 3 + 1], nz = out.normals[centerIdx * 3 + 2];
    const s45 = Math.SQRT1_2;
    assert.ok(Math.abs(nx - s45) < 0.02 && Math.abs(ny) < 0.02 && Math.abs(nz - s45) < 0.02, `skinned normal [${nx.toFixed(3)}, ${ny.toFixed(3)}, ${nz.toFixed(3)}] matches 45° Y rotation`);
  }
});
