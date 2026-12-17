import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';

import {
  MATERIAL_KEYS, createScene, normalizeMaterial, srgbToLinear, linearToSrgb,
} from '../src/core/index.mjs';
import * as geom from '../src/geom/index.mjs';
import { defineMaterial } from '../src/field/index.mjs';
import { OrbitCameraController } from '../src/viewer/index.mjs';
import { renderSoftware } from '../src/viewer/software.mjs';
import { createLight } from '../src/viewer/software-light.mjs';
import { WebGl2FallbackRenderer } from '../src/viewer/webgl2.mjs';
import { glFieldFs, packGlMat } from '../src/viewer/viewer-io.mjs';

function makeQuad(size = 2) {
  const h = size * 0.5;
  return {
    positions: new Float32Array([-h, -h, 0, h, -h, 0, h, h, 0, -h, h, 0]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]),
    uvs: new Float32Array([0, 1, 1, 1, 1, 0, 0, 0]),
    uvs1: new Float32Array([0, 1, 1, 1, 1, 0, 0, 0]),
    tangents: new Float32Array([1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1]),
    attributes: new Float32Array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]),
    indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    vertexCount: 4,
    indexCount: 6,
  };
}

function samplePixel(img, x, y) {
  const o = (y * img.width + x) * 4;
  return [img.rgba[o], img.rgba[o + 1], img.rgba[o + 2], img.rgba[o + 3]];
}

function meanRegion(img, x0, y0, x1, y1) {
  const sum = [0, 0, 0];
  let n = 0;
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const o = (y * img.width + x) * 4;
      sum[0] += img.rgba[o];
      sum[1] += img.rgba[o + 1];
      sum[2] += img.rgba[o + 2];
      n++;
    }
  }
  return sum.map((v) => v / Math.max(1, n));
}

function luma(rgb) {
  return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
}

// ============================================================================
// 1. GE-112 & GE-137: Core material normalization, FIELD_KEYS, and packGlMat
// ============================================================================
test('GE-112 & GE-137: clearcoatIor normalizes/clamps cleanly, normalSpace warns zero times, packGlMat preserves M[23] layout', () => {
  assert.ok(MATERIAL_KEYS.has('clearcoatIor'), 'MATERIAL_KEYS must include clearcoatIor');
  assert.equal(normalizeMaterial().clearcoatIor, 1.5);
  assert.equal(normalizeMaterial({ clearcoatIor: 1.333 }).clearcoatIor, 1.333);

  const issues = [];
  const report = (item) => issues.push(item);
  assert.equal(normalizeMaterial({ id: 'lo', clearcoatIor: 0.5 }, report).clearcoatIor, 1.0);
  assert.equal(normalizeMaterial({ id: 'hi', clearcoatIor: 5.0 }, report).clearcoatIor, 3.0);
  assert.equal(normalizeMaterial({ id: 'nan', clearcoatIor: NaN }, report).clearcoatIor, 1.5);
  assert.deepEqual(issues.map((i) => i.code), ['RANGE', 'RANGE', 'NON_FINITE_VALUE']);

  // Idempotence
  const norm = normalizeMaterial({ color: '#8899aa', clearcoat: 1, clearcoatIor: 1.333, clearcoatRoughness: 0.02 });
  const { wrapS: _ws, wrapT: _wt, ...rest } = norm;
  const roundIssues = [];
  const { wrapS: _ws2, wrapT: _wt2, ...again } = normalizeMaterial(rest, (i) => roundIssues.push(i));
  assert.deepEqual(roundIssues, []);
  assert.deepEqual(again, rest);

  // defineMaterial with normalSpace: 'world' produces zero warnings in normalizeMaterial
  const worldMat = defineMaterial((b) => ({
    color: [0.5, 0.5, 0.5],
    roughness: 0.4,
    normal: b.vec3(0, 1, 0),
  }), { id: 'world-mat', normalSpace: 'world' });
  const fieldIssues = [];
  const normField = normalizeMaterial(worldMat, (i) => fieldIssues.push(i));
  assert.deepEqual(fieldIssues, [], `normalizeMaterial should emit 0 warnings on normalSpace: 'world'; got ${JSON.stringify(fieldIssues)}`);
  assert.equal(normField.normalSpace, 'world');

  // packGlMat packing verification (92 floats = M[23])
  const mCc = normalizeMaterial({
    color: [0.1, 0.1, 0.1],
    clearcoat: 1,
    clearcoatRoughness: 0.02,
    clearcoatIor: 1.333,
    clearcoatMode: 'additive',
    ssss: true,
    ssssStrength: 0.75,
    clearcoatNormalTexture: { rgba: new Uint8Array([128, 128, 255, 255]), width: 1, height: 1, texCoord: 1, scale: 0.65, uvOffset: [0.1, 0.2], uvScale: [2, 3], uvRotation: Math.PI / 2 },
  });
  const packed = packGlMat(mCc, [null, null, null, null, null, null, null, { ready: true }]);
  assert.equal(packed.length, 92, 'packGlMat must preserve exact M[23] (92-float) stride');
  assert.equal(packed[38] & 128, 128, 'tm bit 7 (128) must flag clearcoatNormalTexture');
  assert.equal(packed[39] & 64, 64, 'um bit 6 (64) must flag clearcoatNormalTexture texCoord === 1');
  assert.equal(packed[58], 1, 'M[14].z must encode clearcoatMode === additive');
  assert.ok(Math.abs(packed[59] - 1.333) < 1e-5, 'M[14].w must encode clearcoatIor');
  assert.ok(Math.abs(packed[66] - 0.65) < 1e-5, 'M[16].z must encode clearcoatNormalTexture.scale');
  assert.ok(Math.abs(packed[67] - 0.75) < 1e-5, 'M[16].w must encode ssssStrength');
  assert.ok(Math.abs(packed[74] - 0.1) < 1e-5 && Math.abs(packed[75] - 0.2) < 1e-5, 'M[18].zw must encode cc normal uvOffset');
  assert.ok(Math.abs(packed[82] - 2) < 1e-5 && Math.abs(packed[83] - 3) < 1e-5, 'M[20].zw must encode cc normal uvScale');
  assert.ok(Math.abs(packed[90]) < 1e-5 && Math.abs(packed[91] - 1) < 1e-5, 'M[22].zw must encode cc normal cos/sin rotation');
});

// ============================================================================
// 2. GE-112: clearcoatIor material setting & per-pixel field channel on Software
// ============================================================================
test('GE-112: Software renderer honors clearcoatIor monotonically (1.0 < 1.333 < 1.5 < 2.4) and per-pixel fo.clearcoatIor', () => {
  const quad = makeQuad(2);
  const env = { preset: 'outdoor', sunDir: [0, 0, 1], sunColor: [1, 1, 1], sunIntensity: 4, ambientIntensity: 0.05 };
  const cam = new OrbitCameraController({ eye: [0, 0, 2.2], target: [0, 0, 0], fovDeg: 45, near: 0.1, far: 50 });

  const lumas = [];
  for (const clearcoatIor of [1.0, 1.333, 1.5, 2.4]) {
    const sc = createScene(env);
    sc.add('q', quad, { color: [0.02, 0.02, 0.02], roughness: 0.9, clearcoat: 1, clearcoatRoughness: 0.08, clearcoatIor });
    const img = renderSoftware(sc, cam, { width: 48, height: 48, toneMapping: 'none' });
    lumas.push(luma(meanRegion(img, 20, 20, 28, 28)));
  }
  assert.ok(lumas[0] < lumas[1] && lumas[1] < lumas[2] && lumas[2] < lumas[3],
    `clearcoat specular must increase monotonically with clearcoatIor [1.0, 1.333, 1.5, 2.4]; got ${lumas.map((v) => v.toFixed(2))}`);

  // Per-pixel field clearcoatIor: left half 1.0 (F0 = 0), right half 2.4 (F0 ≈ 0.17)
  const fieldMat = defineMaterial((b) => ({
    color: [0.02, 0.02, 0.02],
    roughness: 0.9,
    clearcoat: 1.0,
    clearcoatRoughness: 0.08,
    clearcoatIor: b.uv.x.gt(0.5).select(2.4, 1.0),
  }), { id: 'cc-ior-split' });
  const sc2 = createScene(env);
  sc2.add('q', quad, fieldMat);
  const img2 = renderSoftware(sc2, cam, { width: 64, height: 64, toneMapping: 'none' });
  const leftL = luma(meanRegion(img2, 16, 28, 24, 36));
  const rightL = luma(meanRegion(img2, 40, 28, 48, 36));
  assert.ok(rightL > leftL + 30, `field fo.clearcoatIor=2.4 right half (${rightL.toFixed(1)}) must be much brighter than 1.0 left half (${leftL.toFixed(1)})`);
});

// ============================================================================
// 3. GE-136: clearcoatNormalTexture & field fo.clearcoatNormal (tangent & world)
// ============================================================================
test('GE-136: Software renderer shades independent coat normal from clearcoatNormalTexture and field fo.clearcoatNormal', () => {
  const quad = makeQuad(2);
  // Camera along +Z, sun tilted toward +X (+Z) -> half-vector H ≈ normalize([0.45, 0, 0.89]) = [0.45, 0, 0.89]
  const sunDir = [0.8, 0, 0.6];
  const env = { preset: 'outdoor', sunDir, sunColor: [1, 1, 1], sunIntensity: 5, ambientIntensity: 0.05 };
  const cam = new OrbitCameraController({ eye: [0, 0, 2.2], target: [0, 0, 0], fovDeg: 45, near: 0.1, far: 50 });

  // Flat coat normal (0, 0, 1) misses tight coat specular highlight; tilted coat normal (+0.45, 0, +0.89) hits H dead-on!
  const flatTex = { rgba: new Uint8Array([128, 128, 255, 255]), width: 1, height: 1 };
  const tiltTex = { rgba: new Uint8Array([Math.round((0.4472 * 0.5 + 0.5) * 255), 128, Math.round((0.8944 * 0.5 + 0.5) * 255), 255]), width: 1, height: 1 };

  const scFlat = createScene(env);
  scFlat.add('q', quad, { color: [0.01, 0.01, 0.01], roughness: 0.9, clearcoat: 1, clearcoatRoughness: 0.12, clearcoatNormalTexture: flatTex });
  const imgFlat = renderSoftware(scFlat, cam, { width: 48, height: 48, toneMapping: 'none' });

  const scTilt = createScene(env);
  scTilt.add('q', quad, { color: [0.01, 0.01, 0.01], roughness: 0.9, clearcoat: 1, clearcoatRoughness: 0.12, clearcoatNormalTexture: tiltTex });
  const imgTilt = renderSoftware(scTilt, cam, { width: 48, height: 48, toneMapping: 'none' });

  const lFlat = luma(meanRegion(imgFlat, 22, 22, 26, 26));
  const lTilt = luma(meanRegion(imgTilt, 22, 22, 26, 26));
  assert.ok(lTilt > lFlat + 120, `tilted clearcoatNormalTexture (${lTilt.toFixed(1)}) must catch specular peak vs flat (${lFlat.toFixed(1)})`);
  // Base normal AOV must stay unperturbed [0, 0, 1]
  const cIdx = (24 * 48 + 24) * 3;
  assert.ok(Math.abs(imgTilt.normals[cIdx]) < 1e-4 && Math.abs(imgTilt.normals[cIdx + 2] - 1) < 1e-4, 'clearcoatNormalTexture must leave base normal N unchanged');

  // Field fo.clearcoatNormal in tangent space AND world space
  for (const normalSpace of ['tangent', 'world']) {
    const fMat = defineMaterial((b) => ({
      color: [0.01, 0.01, 0.01],
      roughness: 0.9,
      clearcoat: 1,
      clearcoatRoughness: 0.12,
      clearcoatNormal: b.vec3(0.4472, 0, 0.8944),
    }), { id: `cc-norm-${normalSpace}`, normalSpace });
    const scF = createScene(env);
    scF.add('q', quad, fMat);
    const imgF = renderSoftware(scF, cam, { width: 48, height: 48, toneMapping: 'none' });
    const lF = luma(meanRegion(imgF, 22, 22, 26, 26));
    assert.ok(lF > lFlat + 120, `field fo.clearcoatNormal (${normalSpace}) (${lF.toFixed(1)}) must catch coat highlight vs flat (${lFlat.toFixed(1)})`);
  }
});

// ============================================================================
// 4. GE-028 & GE-113: 0.02 coat floor + Kulla-Conty white-furnace conservation
// ============================================================================
test('GE-028 & GE-113: 0.02 coat roughness floor sharpens peak & live BRDF white-furnace albedo stays <= 1.02 at 0..85 deg', () => {
  // Verify 0.02 coat floor (alpha = 4e-4) produces a strictly brighter on-axis GGX peak than 0.05 (alpha = 0.0025)
  const cam0 = { eye: [0, 0, 1], view: new Float32Array(16), projGL: new Float32Array(16), far: 100 };
  const envOn = {
    preset: 'studio', sunDir: [0, 0, 1], sunColor: [1, 1, 1], sunIntensity: 1, ambientIntensity: 0.05,
    skyZenith: [0, 0, 0], skyHorizon: [0, 0, 0], groundColor: [0, 0, 0], fogDensity: 0, fogHeightFalloff: 0.01, waterLevel: -10, softboxes: [],
  };
  const envOff = { ...envOn, sunIntensity: 0 };
  const lOn = createLight(envOn, cam0, 0), lOff = createLight(envOff, cam0, 0);
  const peakOf = (cr) => {
    const m = normalizeMaterial({ color: [0, 0, 0], roughness: 0.8, clearcoat: 1, clearcoatRoughness: cr });
    const a = [0, 0, 0], b = [0, 0, 0];
    lOn.surface(0, 0, 0, 0, 0, 1, m, [0, 0, 0], 0.8, 0, 1, 1, [0, 0, 0], a);
    lOff.surface(0, 0, 0, 0, 0, 1, m, [0, 0, 0], 0.8, 0, 1, 1, [0, 0, 0], b);
    return a[0] - b[0];
  };
  const p02 = peakOf(0.02), p05 = peakOf(0.05);
  assert.ok(p02 > p05 * 20, `0.02 coat floor peak (${p02.toFixed(1)}) must be >20x higher than 0.05 (${p05.toFixed(1)})`);

  // Verify layered vs additive clearcoatMode remains distinct
  const mLay = normalizeMaterial({ color: [1, 1, 1], roughness: 0.5, clearcoat: 1, clearcoatRoughness: 0.3, clearcoatMode: 'layered' });
  const mAdd = normalizeMaterial({ color: [1, 1, 1], roughness: 0.5, clearcoat: 1, clearcoatRoughness: 0.3, clearcoatMode: 'additive' });
  const outLay = [0, 0, 0], outAdd = [0, 0, 0], baseLay = [0, 0, 0], baseAdd = [0, 0, 0];
  lOn.surface(0, 0, 0, 0, 0, 1, mLay, [1, 1, 1], 0.5, 0, 1, 1, [0, 0, 0], outLay);
  lOff.surface(0, 0, 0, 0, 0, 1, mLay, [1, 1, 1], 0.5, 0, 1, 1, [0, 0, 0], baseLay);
  lOn.surface(0, 0, 0, 0, 0, 1, mAdd, [1, 1, 1], 0.5, 0, 1, 1, [0, 0, 0], outAdd);
  lOff.surface(0, 0, 0, 0, 0, 1, mAdd, [1, 1, 1], 0.5, 0, 1, 1, [0, 0, 0], baseAdd);
  assert.ok((outAdd[0] - baseAdd[0]) > (outLay[0] - baseLay[0]), 'additive clearcoatMode must remain strictly brighter than layered');

  // Numerical white-furnace hemispherical-albedo integration on LIVE createLight().surface()
  // Integrates f_direct(V, L) * (N.L) over the full hemisphere using 2-component MIS (cosine + GGX base + GGX coat)
  function integrateFurnace(matDesc, deg) {
    const m = normalizeMaterial(matDesc);
    const tv = (deg * Math.PI) / 180;
    const vx = Math.sin(tv), vz = Math.cos(tv);
    const cam = { eye: [vx, 0, vz], view: new Float32Array(16), projGL: new Float32Array(16), far: 100 };
    const baseEnv = { ...envOn, sunDir: [0, 0, 1], sunIntensity: 0 };
    const offL = createLight(baseEnv, cam, 0);
    const amb = [0, 0, 0];
    offL.surface(0, 0, 0, 0, 0, 1, m, [1, 1, 1], m.roughness, 0, m.clearcoat, 1, [0, 0, 0], amb);

    const aBase = Math.max(m.roughness * m.roughness, 0.0025);
    const aCoat = Math.max(Math.max(m.clearcoatRoughness, 0.02) ** 2, 4e-4);
    const hasCoat = m.clearcoat > 0.005;
    const evalDirect = (lx, ly, lz) => {
      const l = createLight({ ...envOn, sunDir: [lx, ly, lz], sunIntensity: 1 }, cam, 0);
      const out = [0, 0, 0];
      l.surface(0, 0, 0, 0, 0, 1, m, [1, 1, 1], m.roughness, 0, m.clearcoat, 1, [0, 0, 0], out);
      return out[0] - amb[0]; // already includes * nl
    };
    const ggxPdfL = (lx, ly, lz, a) => {
      const hx = vx + lx, hy = ly, hz = vz + lz, hl = Math.hypot(hx, hy, hz) || 1;
      const nh = Math.max(hz / hl, 0), vh = Math.max((vx * hx + vz * hz) / hl, 1e-6);
      const k = a / Math.max(1 - nh * nh + (nh * a) * (nh * a), 1e-7);
      const D = (k * k) / Math.PI;
      return (D * nh) / (4 * vh);
    };
    const cosPdf = (lz) => lz / Math.PI;
    const wCos = 0.5, wBase = hasCoat ? 0.25 : 0.5, wCoat = hasCoat ? 0.25 : 0;
    const mixPdf = (lx, ly, lz) => wCos * cosPdf(lz) + wBase * ggxPdfL(lx, ly, lz, aBase) + (hasCoat ? wCoat * ggxPdfL(lx, ly, lz, aCoat) : 0);

    // Deterministic stratified 3-strategy MIS quadrature
    const N1 = 20, N2 = 16, tot = N1 * N2;
    let sum = 0;
    for (let i = 0; i < N1; i++) {
      const u1 = (i + 0.5) / N1;
      for (let j = 0; j < N2; j++) {
        const u2 = (j + 0.5) / N2, phi = 2 * Math.PI * u2, cp = Math.cos(phi), sp = Math.sin(phi);
        // 1. Cosine-weighted hemisphere sample
        {
          const lz = Math.sqrt(u1), st = Math.sqrt(1 - u1), lx = st * cp, ly = st * sp;
          sum += (wCos * evalDirect(lx, ly, lz)) / Math.max(mixPdf(lx, ly, lz), 1e-9);
        }
        // 2. Base GGX sample
        {
          const a2 = aBase * aBase, cos2 = (1 - u1) / (1 + (a2 - 1) * u1), nh = Math.sqrt(cos2), sh = Math.sqrt(Math.max(1 - cos2, 0));
          const hx = sh * cp, hy = sh * sp, hz = nh, vh = vx * hx + vz * hz;
          const lx = 2 * vh * hx - vx, ly = 2 * vh * hy, lz = 2 * vh * hz - vz;
          if (lz > 1e-4 && vh > 1e-5) sum += (wBase * evalDirect(lx, ly, lz)) / Math.max(mixPdf(lx, ly, lz), 1e-9);
        }
        // 3. Coat GGX sample
        if (hasCoat) {
          const a2 = aCoat * aCoat, cos2 = (1 - u1) / (1 + (a2 - 1) * u1), nh = Math.sqrt(cos2), sh = Math.sqrt(Math.max(1 - cos2, 0));
          const hx = sh * cp, hy = sh * sp, hz = nh, vh = vx * hx + vz * hz;
          const lx = 2 * vh * hx - vx, ly = 2 * vh * hy, lz = 2 * vh * hz - vz;
          if (lz > 1e-4 && vh > 1e-5) sum += (wCoat * evalDirect(lx, ly, lz)) / Math.max(mixPdf(lx, ly, lz), 1e-9);
        }
      }
    }
    return sum / tot;
  }

  const cases = [
    ['dielectric r=0.5', { color: [1, 1, 1], roughness: 0.5 }],
    ['dielectric r=0.2', { color: [1, 1, 1], roughness: 0.2 }],
    ['dielectric r=0.9', { color: [1, 1, 1], roughness: 0.9 }],
    ['coat=1 cr=0.3 ior=1.5', { color: [1, 1, 1], roughness: 0.5, clearcoat: 1, clearcoatRoughness: 0.3, clearcoatIor: 1.5 }],
    ['coat=1 cr=0.3 ior=1.333', { color: [1, 1, 1], roughness: 0.5, clearcoat: 1, clearcoatRoughness: 0.3, clearcoatIor: 1.333 }],
    ['coat=1 cr=0.02 ior=1.5', { color: [1, 1, 1], roughness: 0.5, clearcoat: 1, clearcoatRoughness: 0.02, clearcoatIor: 1.5 }],
  ];
  for (const [label, desc] of cases) {
    for (const deg of [0, 45, 60, 80, 85]) {
      const alb = integrateFurnace(desc, deg);
      assert.ok(alb >= 0.93 && alb <= 1.02, `white-furnace ${label} @ ${deg}deg = ${alb.toFixed(4)} (must be in [0.93, 1.02])`);
    }
  }
});

// ============================================================================
// 5. GE-137 & GE-013: normalSpace: 'world' + unbumped TBN / normal-before-bump order
// ============================================================================
test('GE-137 & GE-013: normalSpace world bypasses TBN in Software & glFieldFs, and glFieldFs applies o.normal before height bump', () => {
  const quad = makeQuad(2);
  const env = { preset: 'outdoor', sunDir: [0, 1, 0], sunColor: [1, 1, 1], sunIntensity: 2, ambientIntensity: 0.2 };
  const cam = new OrbitCameraController({ eye: [0, 0, 2.5], target: [0, 0, 0], fovDeg: 45, near: 0.1, far: 50 });

  // World-space normal [0, 1, 0] (+Y) must stay [0, 1, 0] even when mesh is tilted/rotated!
  const worldMat = defineMaterial((b) => ({
    color: [0.6, 0.6, 0.6],
    roughness: 0.5,
    normal: b.vec3(0, 1, 0),
  }), { id: 'world-up', normalSpace: 'world' });
  const sc = createScene(env);
  sc.add('q', quad, worldMat, { rot: [0.25, 0.35, 0.4] });
  const img = renderSoftware(sc, cam, { width: 48, height: 48 });
  const o = (24 * 48 + 24) * 3;
  assert.ok(Math.abs(img.normals[o]) < 1e-4 && Math.abs(img.normals[o + 1] - 1) < 1e-4 && Math.abs(img.normals[o + 2]) < 1e-4,
    `normalSpace: 'world' normal must be exact world [0,1,0], got [${img.normals[o]}, ${img.normals[o + 1]}, ${img.normals[o + 2]}]`);

  // World-space zero normal falls back cleanly to geometric normal Ng
  const worldZero = defineMaterial((b) => ({
    color: [0.6, 0.6, 0.6],
    roughness: 0.5,
    normal: b.vec3(0, 0, 0),
  }), { id: 'world-zero', normalSpace: 'world' });
  const scZ = createScene(env);
  scZ.add('q', quad, worldZero);
  const imgZ = renderSoftware(scZ, cam, { width: 32, height: 32 });
  const oz = (16 * 32 + 16) * 3;
  assert.ok(Math.abs(imgZ.normals[oz + 2] - 1) < 1e-4, `zero world normal must fall back to Ng [0,0,1], got [${imgZ.normals[oz]}, ${imgZ.normals[oz + 1]}, ${imgZ.normals[oz + 2]}]`);

  // Verify glFieldFs normalSpace: 'world' omits ftbn and uses direct world-space normal
  const worldCoatMat = defineMaterial((b) => ({
    color: [0.5, 0.5, 0.5],
    roughness: 0.4,
    normal: b.vec3(0, 1, 0),
    clearcoat: 1,
    clearcoatNormal: b.vec3(0, 0, 1),
  }), { id: 'world-coat', normalSpace: 'world' });
  const fsWorld = glFieldFs(worldCoatMat.fieldGraph.glsl, [], null, { normalSpace: 'world' });
  assert.ok(fsWorld.includes('N=fnl2>1e-8?fn0*inversesqrt(fnl2):G;'), 'glFieldFs world normal must skip ftbn and fallback to G');
  assert.ok(fsWorld.includes('g4_fCcN=fcl2>1e-8?fc0*inversesqrt(fcl2):G;'), 'glFieldFs world clearcoatNormal must skip ctbn and fallback to G');
  assert.ok(!fsWorld.includes('ftbn') && !fsWorld.includes('ctbn'), 'world normalSpace must not emit ftbn/ctbn');

  // Verify GE-013 order: tangent-space o.normal applied BEFORE height bump, height bump perturbs N (not G)
  const normBumpMat = defineMaterial((b) => ({
    color: [0.5, 0.5, 0.5],
    roughness: 0.4,
    normal: b.vec3(0.2, 0.1, 0.97),
    height: b.sin(b.uv.x.mul(10)).mul(0.2),
  }), { id: 'norm-bump' });
  const fsNb = glFieldFs(normBumpMat.fieldGraph.glsl, []);
  const iNorm = fsNb.indexOf('vec3 fn0=o.normal;');
  const iHeight = fsNb.indexOf('dFdx(o.height)');
  assert.ok(iNorm > 0 && iHeight > 0 && iNorm < iHeight, `o.normal (${iNorm}) must be applied BEFORE height bump (${iHeight})`);
  assert.ok(fsNb.includes('N=normalize(N-(dFdx(o.height)*r+dFdy(o.height)*q)/d*(M[5].y*.35))'), 'height bump must perturb N rather than overwriting from G');
});

// ============================================================================
// 6. GE-111: Per-pixel thickness channel drives backlit SSS attenuation
// ============================================================================
test('GE-111: field fo.thickness modulates backlit transmission in Software & wires g4_fTh in glFieldFs', () => {
  const quad = makeQuad(2);
  // Sun directly behind the quad (-Z), camera in front (+Z) -> pure backlit transmission!
  const env = { preset: 'outdoor', sunDir: [0, 0, -1], sunColor: [1, 1, 1], sunIntensity: 5, ambientIntensity: 0.05 };
  const cam = new OrbitCameraController({ eye: [0, 0, 2.2], target: [0, 0, 0], fovDeg: 45, near: 0.1, far: 50 });
  const skinMat = defineMaterial((b) => ({
    color: [0.85, 0.72, 0.65],
    roughness: 0.5,
    sss: 0.85,
    thickness: b.uv.x.lt(0.5).select(0.05, 0.95),
  }), { id: 'dermal-thickness' });

  const sc = createScene(env);
  sc.add('q', quad, skinMat);
  const img = renderSoftware(sc, cam, { width: 64, height: 64, toneMapping: 'none' });
  const thinRgb = meanRegion(img, 14, 26, 24, 38);
  const thickRgb = meanRegion(img, 40, 26, 50, 38);
  assert.ok(luma(thinRgb) > luma(thickRgb) + 30, `thin half (${thinRgb.map((v) => v.toFixed(1))}) must transmit much more backlight than thick half (${thickRgb.map((v) => v.toFixed(1))})`);
  assert.ok(thinRgb[0] > thinRgb[2], `dermal backlit transmission must be red-warm (R=${thinRgb[0].toFixed(1)} > B=${thinRgb[2].toFixed(1)})`);

  const fs = glFieldFs(skinMat.fieldGraph.glsl, []);
  assert.ok(fs.includes('g4_fTh=clamp(o.thickness,0.,1.);'), 'glFieldFs must wire g4_fTh when G4MaterialOut declares thickness');
  assert.ok(fs.includes('g4_fCr=clamp(o.clearcoatRoughness,.02,.95);') || !fs.includes('g4_fCr='), 'glFieldFs must only emit g4_fCr when declared');
});

// ============================================================================
// 7. GE-114 & GE-145: Software sampleTexture({ level, grad }) and loadTexture exact integer fetch
// ============================================================================
test('GE-114 & GE-145: Software supports sampleTexture({ level, grad }) mip box-filtering and exact integer loadTexture', () => {
  const quad = makeQuad(2);
  const env = { preset: 'studio', ambientIntensity: 1, sunIntensity: 0 };
  const cam = new OrbitCameraController({ eye: [0, 0, 2.2], target: [0, 0, 0], fovDeg: 45, near: 0.1, far: 50 });

  // 4x4 high-contrast linear black/white checkerboard (0 or 255)
  const chk = new Uint8Array(4 * 4 * 4);
  for (let y = 0; y < 4; y++) {
    for (let x = 0; x < 4; x++) {
      const v = (x + y) & 1 ? 255 : 0;
      const o = (y * 4 + x) * 4;
      chk[o] = chk[o + 1] = chk[o + 2] = v; chk[o + 3] = 255;
    }
  }

  // level: 0 preserves sharp black/white pixels; level: 1 averages 2x2 blocks to exact linear 0.5!
  const matLod0 = defineMaterial((b) => ({
    color: b.sampleTexture(b.uv, { texture: 'chk', level: 0 }).rgb,
    roughness: 0.5,
  }), { id: 'lod0', unlit: true, textures: { chk: { source: { rgba: chk, width: 4, height: 4 } } } });
  const matLod1 = defineMaterial((b) => ({
    color: b.sampleTexture(b.uv, { texture: 'chk', level: 1 }).rgb,
    roughness: 0.5,
  }), { id: 'lod1', unlit: true, textures: { chk: { source: { rgba: chk, width: 4, height: 4 } } } });
  const matGrad = defineMaterial((b) => ({
    color: b.sampleTexture(b.uv, { texture: 'chk', grad: [b.vec2(2.0, 0.0), b.vec2(0.0, 2.0)] }).rgb,
    roughness: 0.5,
  }), { id: 'grad', unlit: true, textures: { chk: { source: { rgba: chk, width: 4, height: 4 } } } });

  const renderUnlit = (m) => {
    const sc = createScene(env);
    sc.add('q', quad, m);
    return renderSoftware(sc, cam, { width: 48, height: 48, toneMapping: 'none' });
  };

  const img0 = renderUnlit(matLod0);
  const img1 = renderUnlit(matLod1);
  const imgG = renderUnlit(matGrad);

  // Measure contrast across interior quad pixels
  const spread = (img) => {
    let mn = 255, mx = 0;
    for (let y = 16; y <= 32; y++) for (let x = 16; x <= 32; x++) {
      const r = samplePixel(img, x, y)[0];
      if (r < mn) mn = r; if (r > mx) mx = r;
    }
    return [mn, mx];
  };
  const [mn0, mx0] = spread(img0);
  const [mn1, mx1] = spread(img1);
  const [mnG, mxG] = spread(imgG);
  assert.ok(mx0 - mn0 > 200, `level=0 checkerboard must preserve full contrast, got [${mn0}, ${mx0}]`);
  const srgbHalf = Math.round(linearToSrgb(0.5) * 255); // ~188
  assert.ok(mx1 - mn1 <= 2 && Math.abs(mn1 - srgbHalf) <= 2, `level=1 checkerboard must box-filter to linear 0.5 (~${srgbHalf} sRGB), got [${mn1}, ${mx1}]`);
  assert.ok(mxG - mnG <= 2 && Math.abs(mnG - srgbHalf) <= 2, `large grad must select mip >= 1 (~${srgbHalf} sRGB), got [${mnG}, ${mxG}]`);

  // GE-145: Exact unfiltered integer loadTexture on Float32Array 2D LUT + 2D-array layer selection
  const lut = new Float32Array([
    0.1, 0.2, 0.3, 1.0,  0.9, 0.1, 0.2, 1.0,
    0.2, 0.8, 0.1, 1.0,  0.2, 0.3, 0.95, 1.0,
  ]);
  const matLoad = defineMaterial((c) => {
    const t01 = c.loadTexture(c.vec2(1, 0), { texture: 'lut' });
    const t11 = c.loadTexture(c.vec2(1, 1), { texture: 'lut' });
    return {
      color: c.uv.x.lt(0.5).select(t01.rgb, t11.rgb),
      roughness: c.float(0.5),
    };
  }, { id: 'lut-load', unlit: true, textures: { lut: { source: { rgba: lut, width: 2, height: 2 } } } });
  const imgL = renderUnlit(matLoad);
  const pxLeft = samplePixel(imgL, 18, 24);
  const pxRight = samplePixel(imgL, 30, 24);
  assert.ok(Math.abs(srgbToLinear(pxLeft[0] / 255) - 0.9) < 0.02 && Math.abs(srgbToLinear(pxLeft[1] / 255) - 0.1) < 0.02,
    `loadTexture(1,0) must fetch exact [0.9,0.1,0.2], got sRGB [${pxLeft.slice(0, 3)}]`);
  assert.ok(Math.abs(srgbToLinear(pxRight[2] / 255) - 0.95) < 0.02 && Math.abs(srgbToLinear(pxRight[0] / 255) - 0.2) < 0.02,
    `loadTexture(1,1) must fetch exact [0.2,0.3,0.95], got sRGB [${pxRight.slice(0, 3)}]`);

  // 2D-array exact layer fetch via loadTexture
  const arr = new Uint8Array([
    255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, // layer 0: pure red
    0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255, // layer 1: pure blue
  ]);
  const matArr = defineMaterial((c) => {
    const tex = c.loadTexture(c.vec2(0, 0), { texture: 'arr', layer: 1 });
    return { color: tex.rgb, roughness: c.float(0.5) };
  }, { id: 'arr-load', unlit: true, textures: { arr: { dimension: '2d-array', source: { rgba: arr, width: 2, height: 2, depth: 2 } } } });
  const imgA = renderUnlit(matArr);
  const pxA = samplePixel(imgA, 24, 24);
  assert.deepEqual(pxA.slice(0, 3), [0, 0, 255], `loadTexture 2d-array layer 1 must be pure blue, got ${pxA.slice(0, 3)}`);
});

// ============================================================================
// 8. Live glslangValidator GLSL ES 3.00 Validation & WebGL 2 Binding Audit
// ============================================================================
test('WebGL 2 Wave B shaders compile cleanly with live glslangValidator & bind uCcNormMap / RGBA32F / mipmapped extTex without unit collisions', async () => {
  const capturedShaders = [];
  const texUploads = [];
  const mipCalls = [];
  const boundTex = [];
  const uniformInts = new Map();

  function createMockGl() {
    let id = 1;
    let curUnit = 0;
    const programs = new Map();
    const shaders = new Map();
    const gl = {
      VERTEX_SHADER: 0x8B31, FRAGMENT_SHADER: 0x8B30, LINK_STATUS: 0x8B82, ACTIVE_UNIFORMS: 0x8B86,
      TEXTURE0: 0x84C0, TEXTURE_2D: 0x0DE1, TEXTURE_2D_ARRAY: 0x8C1A, TEXTURE_3D: 0x806F, TEXTURE_CUBE_MAP: 0x8513,
      TEXTURE_CUBE_MAP_POSITIVE_X: 0x8515,
      RGBA: 0x1908, RGBA8: 0x8058, SRGB8_ALPHA8: 0x8C43, RGBA32F: 0x8814, RGB8: 0x8051,
      DEPTH_COMPONENT24: 0x81A6, DEPTH_COMPONENT: 0x1902, DEPTH_ATTACHMENT: 0x8D00,
      UNSIGNED_BYTE: 0x1401, UNSIGNED_INT: 0x1405, UNSIGNED_SHORT: 0x1403, FLOAT: 0x1406,
      LINEAR: 0x2601, NEAREST: 0x2600, LINEAR_MIPMAP_LINEAR: 0x2703,
      REPEAT: 0x2901, CLAMP_TO_EDGE: 0x812F, MIRRORED_REPEAT: 0x8370,
      TEXTURE_MIN_FILTER: 0x2801, TEXTURE_MAG_FILTER: 0x2800, TEXTURE_WRAP_S: 0x2802, TEXTURE_WRAP_T: 0x2803, TEXTURE_WRAP_R: 0x8072,
      TEXTURE_COMPARE_MODE: 0x884C, COMPARE_REF_TO_TEXTURE: 0x884E,
      ARRAY_BUFFER: 0x8892, ELEMENT_ARRAY_BUFFER: 0x8893, UNIFORM_BUFFER: 0x8A11,
      STATIC_DRAW: 0x88E4, DYNAMIC_DRAW: 0x88E8, FRAMEBUFFER: 0x8D40,
      CULL_FACE: 0x0B44, BLEND: 0x0BE2, DEPTH_TEST: 0x0B71, SCISSOR_TEST: 0x0C11,
      FRONT: 0x0404, BACK: 0x0405, CW: 0x0900, CCW: 0x0901, LEQUAL: 0x0203, ALWAYS: 0x0207,
      COLOR_BUFFER_BIT: 0x4000, DEPTH_BUFFER_BIT: 0x0100, SRC_ALPHA: 0x0302, ONE_MINUS_SRC_ALPHA: 0x0303,
      MAX_TEXTURE_IMAGE_UNITS: 0x8872, drawingBufferWidth: 64, drawingBufferHeight: 64,
      getParameter(p) { return p === 0x8872 ? 16 : 1; },
      getExtension() { return null; },
      isContextLost() { return false; },
      createTexture() { return { id: id++ }; }, deleteTexture() {},
      createFramebuffer() { return { id: id++ }; }, deleteFramebuffer() {},
      createBuffer() { return { id: id++ }; }, deleteBuffer() {},
      createVertexArray() { return { id: id++ }; }, deleteVertexArray() {},
      createSampler() { return { id: id++ }; }, deleteSampler() {},
      createProgram() { const p = { id: id++, shaders: [] }; programs.set(p, p); return p; }, deleteProgram() {},
      createShader(t) { const s = { id: id++, type: t, src: '' }; shaders.set(s, s); return s; }, deleteShader() {},
      shaderSource(s, src) { s.src = src; },
      compileShader() {},
      attachShader(p, s) { p.shaders.push(s); },
      linkProgram(p) { capturedShaders.push({ vs: p.shaders.find((x) => x.type === 0x8B31)?.src, fs: p.shaders.find((x) => x.type === 0x8B30)?.src }); },
      getProgramParameter(p, param) {
        if (param === 0x8B82) return true;
        if (param === 0x8B86) return p._uniforms?.length ?? 20;
        return 0;
      },
      getActiveUniform(p, i) {
        const names = ['M[0]', 'VP', 'W', 'NM', 'E[0]', 'H[0]', 'LC', 'LT[0]', 'A', 'pid', 'bt', 'uNormMap', 'uOrmMap', 'uAoMap', 'uEmisMap', 'uAnisoMap', 'uThickMap', 'uCcNormMap', 'uHdriMap', 'sm', 'uLocSm', 'bg', 'U[0]', 'lut2d', 'arrTex'];
        p._uniforms = names;
        return i < names.length ? { name: names[i] } : null;
      },
      getUniformLocation(p, name) { return { prog: p.id, name }; },
      getUniformBlockIndex() { return -1; },
      uniformBlockBinding() {},
      useProgram() {},
      uniform1i(loc, v) { if (loc) uniformInts.set(loc.name, v); },
      uniform1f() {}, uniform1ui() {}, uniform2f() {}, uniform3fv() {}, uniform4f() {}, uniform4fv() {},
      uniformMatrix3fv() {}, uniformMatrix4fv() {},
      activeTexture(u) { curUnit = u - 0x84C0; },
      bindTexture(target, tex) { boundTex.push({ unit: curUnit, target, tex }); },
      bindSampler(unit, samp) { boundTex.push({ unit, sampler: samp }); },
      samplerParameteri() {},
      texImage2D(target, lv, fmt, w, h, border, srcFmt, type) { texUploads.push({ target, fmt, w, h, type }); },
      texImage3D(target, lv, fmt, w, h, d, border, srcFmt, type) { texUploads.push({ target, fmt, w, h, d, type }); },
      texStorage2D() {}, texSubImage2D() {}, copyTexSubImage2D() {},
      generateMipmap(target) { mipCalls.push(target); },
      texParameteri() {},
      bindFramebuffer() {}, framebufferTexture2D() {},
      bindBuffer() {}, bufferData() {}, bufferSubData() {}, bindBufferBase() {},
      bindVertexArray() {}, enableVertexAttribArray() {}, vertexAttribPointer() {}, vertexAttribDivisor() {}, vertexAttrib4f() {},
      enable() {}, disable() {}, cullFace() {}, frontFace() {}, depthMask() {}, depthFunc() {}, blendFunc() {},
      viewport() {}, scissor() {}, clear() {}, drawElements() {}, drawElementsInstanced() {}, drawArrays() {},
    };
    return gl;
  }

  const mockGl = createMockGl();
  const canvas = { width: 64, height: 64, getContext: () => mockGl };
  const renderer = new WebGl2FallbackRenderer(canvas, { shadows: false });
  await renderer.init(canvas);

  const lutF32 = new Float32Array(2 * 2 * 4).fill(0.5);
  const arrU8 = new Uint8Array(2 * 2 * 2 * 4).fill(200);
  const ccTex = { rgba: new Uint8Array([128, 128, 255, 255]), width: 1, height: 1 };

  const waveBMat = (normalSpace) => defineMaterial((c) => {
    const a = c.sampleTexture(c.uv, { texture: 'arrTex', layer: 1, level: 1 });
    const g = c.sampleTexture(c.uv, { texture: 'arrTex', layer: 0, grad: [c.dpdx(c.uv), c.dpdy(c.uv)] });
    const l = c.loadTexture(c.vec2(0, 0), { texture: 'lut2d', level: 0 });
    const fw = c.fwidth(c.uv.x);
    return {
      color: a.rgb.mul(0.4).add(g.rgb.mul(0.3)).add(l.rgb.mul(0.3)).add(c.vec3(fw, fw, fw).mul(0.01)),
      roughness: c.float(0.35),
      metallic: c.float(0.0),
      height: c.uv.x.sin().mul(0.1),
      normal: c.vec3(0.1, 0.2, 0.97),
      clearcoat: c.float(0.9),
      clearcoatRoughness: c.float(0.02),
      clearcoatIor: c.float(1.333),
      clearcoatNormal: c.vec3(-0.1, 0.2, 0.97),
      thickness: c.float(0.25),
      sss: c.float(0.7),
    };
  }, {
    id: `waveB-${normalSpace}`,
    normalSpace,
    textures: {
      lut2d: { dimension: '2d', source: { rgba: lutF32, width: 2, height: 2 } },
      arrTex: { dimension: '2d-array', source: { rgba: arrU8, width: 2, height: 2, depth: 2 } },
    },
  });

  const sc = createScene({ preset: 'studio' });
  const quad = makeQuad(2);
  sc.add('plainCc', quad, { color: [0.3, 0.4, 0.5], clearcoat: 1, clearcoatIor: 1.333, clearcoatRoughness: 0.02, clearcoatNormalTexture: ccTex });
  sc.add('glassObj', quad, { layer: 'glass', color: [0.9, 0.95, 1], transmission: 0.9, roughness: 0.05 });
  sc.add('fieldTan', quad, waveBMat('tangent'));
  sc.add('fieldWld', quad, waveBMat('world'));
  renderer.setScene(sc);

  const cam = new OrbitCameraController({ eye: [0, 0, 3], target: [0, 0, 0], fovDeg: 45, near: 0.1, far: 100 });
  renderer.render(cam.getCameraState(1), 0);

  // Verify uCcNormMap unit = 3, Float32Array 2D uploaded as RGBA32F/FLOAT, 2d-array mipmapped!
  assert.equal(uniformInts.get('uCcNormMap'), 3, 'uCcNormMap must bind to unit 3 without colliding with extTex (12..15)');
  assert.ok(texUploads.some((u) => u.target === mockGl.TEXTURE_2D && u.fmt === mockGl.RGBA32F && u.type === mockGl.FLOAT),
    'Float32Array 2D external texture must upload as RGBA32F / FLOAT for texelFetch');
  assert.ok(mipCalls.includes(mockGl.TEXTURE_2D_ARRAY), '2d-array RGBA8 external texture must generate mipmaps for textureLod/textureGrad');
  assert.ok(capturedShaders.length >= 5, `expected >= 5 compiled WebGL 2 programs (plain, sky, glass, fieldTan, fieldWld), got ${capturedShaders.length}`);

  // Run live glslangValidator on EVERY captured vertex + fragment shader when installed (Vulkan SDK)
  const probe = spawnSync('glslangValidator', ['--version'], { encoding: 'utf8' });
  if (probe.error?.code !== 'ENOENT') {
    assert.equal(probe.status, 0, `glslangValidator --version failed: ${probe.stderr || probe.error}`);
    for (let i = 0; i < capturedShaders.length; i++) {
      const { vs, fs } = capturedShaders[i];
      if (vs) {
        const rv = spawnSync('glslangValidator', ['--stdin', '-S', 'vert'], { input: vs, encoding: 'utf8' });
        assert.equal(rv.status, 0, `WebGL 2 VS #${i} failed glslangValidator:\n${rv.stdout}\n${rv.stderr}`);
      }
      if (fs) {
        const rf = spawnSync('glslangValidator', ['--stdin', '-S', 'frag'], { input: fs, encoding: 'utf8' });
        assert.equal(rf.status, 0, `WebGL 2 FS #${i} failed glslangValidator:\n${rf.stdout}\n${rf.stderr}`);
      }
    }
  }
  renderer.dispose();
});
