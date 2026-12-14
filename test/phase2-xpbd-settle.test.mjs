// Phase 2 XPBD Cloth Drape, Build-Time Prop Settle (`dropToRest`),
// Scene Style/Decals/AreaLights & Bake Public Entrypoint Tests.
import test from 'node:test';
import assert from 'node:assert/strict';

import { createScene, eulerToQuat, mat4, normalizeLight, normalizeStyle } from '../src/core/index.mjs';
import {
  buildTrimeshBVH,
  createHeightfieldCollider,
  createSpatialWorld,
  drapeCloth,
  dropToRest,
} from '../src/sim/index.mjs';
import {
  bakeSceneSnapshot,
  G4PACK_COMPRESSION,
  G4PACK_FLAGS,
  G4PACK_MAGIC,
  G4PACK_SECTION,
  G4PACK_VERSION,
  inspectSceneSnapshot,
  loadSceneSnapshot,
} from '../src/bake/public.mjs';
import { bevelBox, sphere } from '../src/geom/index.mjs';
import { lintScene } from '../src/agent/index.mjs';

function makeClothGrid(nx, nz, width, depth, yHeight) {
  const positions = new Float32Array((nx + 1) * (nz + 1) * 3);
  const uvs = new Float32Array((nx + 1) * (nz + 1) * 2);
  for (let z = 0; z <= nz; z++) {
    for (let x = 0; x <= nx; x++) {
      const i = z * (nx + 1) + x;
      positions[i * 3] = (x / nx - 0.5) * width;
      positions[i * 3 + 1] = yHeight;
      positions[i * 3 + 2] = (z / nz - 0.5) * depth;
      uvs[i * 2] = x / nx;
      uvs[i * 2 + 1] = z / nz;
    }
  }
  const indices = new Uint32Array(nx * nz * 6);
  let k = 0;
  for (let z = 0; z < nz; z++) {
    for (let x = 0; x < nx; x++) {
      const a = z * (nx + 1) + x, b = a + 1, c = a + nx + 1, d = c + 1;
      indices[k++] = a; indices[k++] = c; indices[k++] = d;
      indices[k++] = a; indices[k++] = d; indices[k++] = b;
    }
  }
  return { positions, uvs, indices };
}

function makeVerticalCurtain(nx, ny, width, height, topY) {
  const positions = new Float32Array((nx + 1) * (ny + 1) * 3);
  for (let y = 0; y <= ny; y++) {
    for (let x = 0; x <= nx; x++) {
      const i = y * (nx + 1) + x;
      positions[i * 3] = (x / nx - 0.5) * width;
      positions[i * 3 + 1] = topY - (y / ny) * height;
      positions[i * 3 + 2] = 0;
    }
  }
  const indices = new Uint32Array(nx * ny * 6);
  let k = 0;
  for (let y = 0; y < ny; y++) {
    for (let x = 0; x < nx; x++) {
      const a = y * (nx + 1) + x, b = a + 1, c = a + nx + 1, d = c + 1;
      indices[k++] = a; indices[k++] = c; indices[k++] = d;
      indices[k++] = a; indices[k++] = d; indices[k++] = b;
    }
  }
  return { positions, indices };
}

// ============================================================================
// 1. Core Scene: style, addDecal, addAreaLight + Bake public entrypoint
// ============================================================================

test('core/scene: scene.style normalization, addDecal OBBs, addAreaLight (rect/disk/tube) & bake/public round-trip', async () => {
  const scene = createScene('studio');
  assert.deepEqual(scene.style, { mode: 'pbr' });

  // String & object style normalization + idempotency
  scene.style = 'toon';
  assert.equal(scene.style.mode, 'toon');
  assert.equal(scene.style.bands, 3);
  assert.ok(Array.isArray(scene.style.shadowTint) && scene.style.shadowTint.length === 3);
  assert.deepEqual(normalizeStyle(scene.style), scene.style);

  const low = scene.setStyle('lowpoly');
  assert.equal(low.mode, 'lowpoly');
  assert.equal(low.flatNormals, true);

  scene.style = { mode: 'toon', bands: 4, shadowTint: '#334466', outlineWidth: 2.5, rimStrength: 0.6 };
  assert.equal(scene.style.bands, 4);
  assert.equal(scene.style.outlineWidth, 2.5);
  assert.ok(scene.style.shadowTint[2] > scene.style.shadowTint[0]);
  assert.throws(() => { scene.style = 'vaporwave'; }, /unknown mode/i);

  // Decals: OBB halfExtents, matrix & invMatrix
  const decal = scene.addDecal({
    id: 'scuff_01',
    pos: [1.5, 0.01, -0.5],
    rot: [0, 0.4, 0],
    size: [1.2, 0.2, 0.8],
    color: '#554433',
    opacity: 0.75,
    roughness: 0.9,
    priority: 2,
  });
  assert.equal(scene.decals.length, 1);
  assert.equal(decal.id, 'scuff_01');
  assert.deepEqual(decal.halfExtents, [0.6, 0.1, 0.4]);
  const prod = mat4.multiply(decal.matrix, decal.invMatrix);
  assert.ok(Math.abs(prod[0] - 1) < 1e-5 && Math.abs(prod[12]) < 1e-5);
  assert.throws(() => scene.addDecal({ halfExtents: [1, 0, 1] }), /positive finite/i);

  // LTC Area Lights (rect, disk, tube) stored cleanly in scene.areaLights alongside scene.lights
  const rect = scene.addAreaLight({ id: 'softbox', shape: 'rect', pos: [0, 3, 1], dir: [0, -1, 0], width: 2.2, height: 1.1, intensity: 18, color: '#fff8ee', twoSided: true });
  const disk = scene.addAreaLight({ id: 'ceiling_disk', shape: 'disk', pos: [2, 3.2, 0], dir: [0, -1, 0], radius: 0.6, intensity: 12 });
  const tube = scene.addAreaLight({ id: 'neon_bar', shape: 'tube', pos: [-2, 2.2, -1], dir: [1, 0, 0], radius: 0.04, length: 1.8, intensity: 24, color: '#44ccff' });
  assert.equal(scene.areaLights.length, 3);
  assert.equal(scene.lights.length, 0);
  assert.equal(rect.type, 'rect');
  assert.equal(disk.type, 'disk');
  assert.equal(tube.type, 'tube');
  assert.throws(() => scene.addAreaLight({ shape: 'pyramid' }), /unknown shape/i);

  // normalizeLight & lintScene stay 100% clean
  const normRect = normalizeLight(rect, 0);
  assert.equal(normRect.shape, 'rect');
  assert.equal(normRect.width, 2.2);
  assert.equal(normRect.twoSided, true);

  scene.add('floor', bevelBox(6, 0.2, 6, 0), { id: 'f', color: '#7a7a7a' }, { pos: [0, -0.1, 0], isGround: true });
  const lint = lintScene(scene, { checkFraming: false });
  assert.equal(lint.diagnostics.filter((d) => d.severity === 'error').length, 0, JSON.stringify(lint.diagnostics));

  // Public bake entrypoint exports + round-trip of style, decals & area lights
  assert.equal(G4PACK_MAGIC, 'G4PK');
  assert.equal(G4PACK_VERSION, 1);
  assert.ok(G4PACK_FLAGS.MESHLETS && G4PACK_SECTION.MANIFEST && G4PACK_COMPRESSION.DEFLATE_RAW);
  const baked = await bakeSceneSnapshot(scene, { compress: 'deflate-raw' });
  const info = inspectSceneSnapshot(baked.bytes);
  assert.equal(info.version, 1);
  const loaded = await loadSceneSnapshot(baked.bytes);
  assert.deepEqual(loaded.scene.style, scene.style);
  assert.equal(loaded.scene.decals.length, 1);
  assert.equal(loaded.scene.decals[0].id, 'scuff_01');
  assert.deepEqual(loaded.scene.decals[0].halfExtents, [0.6, 0.1, 0.4]);
  assert.equal(loaded.scene.areaLights.length, 3);
  assert.equal(loaded.scene.areaLights[2].type, 'tube');
});

// ============================================================================
// 2. XPBD Cloth Drape (Macklin et al., SCA 2019)
// ============================================================================

test('sim/xpbd: drapeCloth drapes smoothly over sphere & TrimeshBVH without penetration', () => {
  const cloth = makeClothGrid(12, 12, 2.0, 2.0, 1.35);
  const origPosCopy = new Float32Array(cloth.positions);

  // Drape over a 0.55 m sphere resting above floor Y=0
  const res = drapeCloth(
    cloth,
    [{ shape: 'sphere', pos: [0, 0.65, 0], radius: 0.55 }],
    { groundY: 0, steps: 90, substeps: 8, iterations: 1, stretchCompliance: 0, bendCompliance: 2e-3, thickness: 0.015 },
  );

  // Input mesh is not mutated by default
  assert.deepEqual(cloth.positions, origPosCopy);
  assert.ok(res.maxDisplacement > 0.4, `expected cloth corners to drape down > 0.4 m, got ${res.maxDisplacement}`);
  assert.ok(res.constraintCount > 200);

  // Verify zero sphere or ground penetration and unit smooth normals
  let centerY = -Infinity, minCornerY = Infinity;
  const vCount = res.positions.length / 3;
  for (let i = 0; i < vCount; i++) {
    const x = res.positions[i * 3], y = res.positions[i * 3 + 1], z = res.positions[i * 3 + 2];
    const distSphere = Math.hypot(x, y - 0.65, z);
    assert.ok(distSphere >= 0.55 - 1e-3, `vertex ${i} penetrated sphere: r=${distSphere}`);
    assert.ok(y >= -1e-3, `vertex ${i} penetrated ground: y=${y}`);
    if (Math.hypot(x, z) < 0.15) centerY = Math.max(centerY, y);
    if (Math.hypot(x, z) > 0.8) minCornerY = Math.min(minCornerY, y);
    const nLen = Math.hypot(res.normals[i * 3], res.normals[i * 3 + 1], res.normals[i * 3 + 2]);
    assert.ok(Math.abs(nLen - 1) < 1e-4);
  }
  assert.ok(centerY > 1.18, `expected center resting atop sphere (y ~= 1.215), got ${centerY}`);
  assert.ok(minCornerY < 0.9, `expected draped edges hanging below sphere top, got ${minCornerY}`);

  // Also test TrimeshBVH collider directly (bevelBox table)
  const tableMesh = bevelBox(1.0, 0.8, 1.0, 0.05);
  const tableBvh = buildTrimeshBVH(tableMesh.positions, tableMesh.indices);
  const tableCloth = makeClothGrid(8, 8, 1.8, 1.8, 0.55);
  const resBvh = drapeCloth(tableCloth, tableBvh, { steps: 50, substeps: 8, groundY: -0.5, thickness: 0.015 });
  assert.ok(resBvh.maxDisplacement > 0.15);
});

test('sim/xpbd: compliance stiffness is independent of iteration count (Macklin SCA 2019) & pins hold', () => {
  const curtain = makeVerticalCurtain(6, 6, 1.2, 1.2, 2.0);
  const pinTopRow = (idx) => idx <= 6; // top row of 7 vertices

  // Elastic compliance 0.25: 1 iteration vs 4 iterations must converge to nearly identical equilibrium sag!
  const run1 = drapeCloth(curtain, [], {
    pins: pinTopRow,
    steps: 140,
    substeps: 10,
    iterations: 1,
    stretchCompliance: 0.25,
    bendCompliance: 0.1,
    damping: 4.0,
    settleSpeed: 0,
  });
  const run4 = drapeCloth(curtain, [], {
    pins: pinTopRow,
    steps: 140,
    substeps: 10,
    iterations: 4,
    stretchCompliance: 0.25,
    bendCompliance: 0.1,
    damping: 4.0,
    settleSpeed: 0,
  });

  // Top-row pins must stay bit-exact at initial coordinates
  for (let i = 0; i <= 6; i++) {
    assert.equal(run1.positions[i * 3], curtain.positions[i * 3]);
    assert.equal(run1.positions[i * 3 + 1], curtain.positions[i * 3 + 1]);
    assert.equal(run1.positions[i * 3 + 2], curtain.positions[i * 3 + 2]);
  }

  // Bottom center vertex sag comparison (iterations=1 vs iterations=4)
  const bottomMid = 6 * 7 + 3;
  const y1 = run1.positions[bottomMid * 3 + 1];
  const y4 = run4.positions[bottomMid * 3 + 1];
  const sag1 = 0.8 - y1;
  const sag4 = 0.8 - y4;
  assert.ok(sag1 > 0.02, `expected noticeable elastic stretch with compliance=2e-2, got sag=${sag1}`);
  const relDiff = Math.abs(sag1 - sag4) / Math.max(sag1, sag4);
  assert.ok(relDiff < 0.08, `XPBD stiffness should be iteration-independent: sag(iter=1)=${sag1.toFixed(4)}, sag(iter=4)=${sag4.toFixed(4)}, relDiff=${relDiff.toFixed(3)}`);

  // Wind billowing shifts unpinned curtain smoothly along +Z
  const windy = drapeCloth(curtain, [], { pins: pinTopRow, wind: [0, 0, 6], steps: 45, substeps: 8 });
  assert.ok(windy.positions[bottomMid * 3 + 2] > 0.35, `expected wind billowing +Z > 0.35, got ${windy.positions[bottomMid * 3 + 2]}`);
});

// ============================================================================
// 3. Build-Time Prop Settle (`dropToRest`)
// ============================================================================

test('sim/xpbd: dropToRest settles boxes & meshes onto floors, 20-deg ramps, heightfields & scenes', () => {
  // 1. Box dropped onto flat table in SpatialWorld
  const w = createSpatialWorld();
  w.addBody({ id: 'table', type: 'static', shape: 'box', halfExtents: [2, 0.4, 2], pos: [0, 0.4, 0] }); // top at Y = 0.8
  const flatRes = dropToRest({ halfExtents: [0.25, 0.15, 0.25], pos: [0, 2.0, 0] }, w);
  assert.equal(flatRes.settled, true);
  assert.ok(Math.abs(flatRes.pos[1] - (0.8 + 0.15)) < 0.015, `expected box center at y ~= 0.95, got ${flatRes.pos[1]}`);
  assert.ok(flatRes.supportPoints.length >= 4);

  // 2. Box dropped onto a 20-degree sloped ramp settles & aligns its local +Y to the ramp normal!
  const tilt = 20 * (Math.PI / 180);
  const rampNormal = [0, Math.cos(tilt), Math.sin(tilt)];
  const rampRes = dropToRest(
    { halfExtents: [0.3, 0.15, 0.3], pos: [0, 1.5, 0] },
    [{ shape: 'plane', normal: rampNormal, d: 0 }],
    { friction: 0.95, maxSeconds: 3.0 },
  );
  // Extract box's local +Y axis from settled matrix (column 1 = m[4], m[5], m[6])
  const upDot = rampRes.matrix[4] * rampNormal[0] + rampRes.matrix[5] * rampNormal[1] + rampRes.matrix[6] * rampNormal[2];
  assert.ok(upDot > 0.96, `expected box to tilt flat onto 20-deg slope (dot > 0.96), got ${upDot.toFixed(4)}`);
  assert.ok(rampRes.restNormal[2] > 0.3);

  // 3. MeshData dropped onto HeightfieldCollider terrain
  const n = 17, size = 16;
  const heights = new Float32Array(n * n);
  for (let z = 0; z < n; z++) for (let x = 0; x < n; x++) heights[z * n + x] = 0.5 + 0.15 * Math.sin(x * 0.4) * Math.cos(z * 0.4);
  const hf = createHeightfieldCollider({ heights, cols: n, rows: n, sizeX: size, sizeZ: size });
  const crate = bevelBox(0.4, 0.3, 0.4, 0.02);
  const hfRes = dropToRest(crate, hf, { pos: [0, 2.2, 0] });
  const groundH = hf.sample(hfRes.pos[0], hfRes.pos[2]).height;
  assert.equal(hfRes.settled, true);
  assert.ok(Math.abs(hfRes.pos[1] - (groundH + 0.15)) < 0.04, `expected crate resting on heightfield (y ~= ${groundH + 0.15}), got ${hfRes.pos[1]}`);

  // 4. Prop dropped directly onto a GelatinScene (builds TrimeshBVHs automatically)
  const sc = createScene('studio');
  sc.add('pedestal', bevelBox(2, 1.0, 2, 0), { id: 'p', color: '#888888' }, { pos: [0, 0.5, 0] }); // top at Y = 1.0
  const orb = sphere(0.2, 12, 8);
  const scRes = dropToRest(orb, sc, { pos: [0, 2.0, 0], allowRotation: false });
  assert.equal(scRes.settled, true);
  assert.ok(Math.abs(scRes.pos[1] - 1.2) < 0.02, `expected sphere resting atop pedestal at y ~= 1.2, got ${scRes.pos[1]}`);
});
