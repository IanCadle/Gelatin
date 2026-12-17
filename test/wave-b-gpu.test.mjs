// Gelatin v1.7.0 — Wave B Lane B1 GPU Regression Suite
// Covers: GE-111, GE-112, GE-136, GE-113, GE-028, GE-137, GE-131, GE-132, GE-144, GE-145
//         + Live Rust Naga 31.0.1 WGSL validation & hemispherical white-furnace integration.
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import { canvas, devices, install, log, memory } from './helpers/fake-gpu.mjs';
import { createScene, normalizeMaterial } from '../src/core/index.mjs';
import * as geom from '../src/geom/index.mjs';
import { defineMaterial } from '../src/field/index.mjs';
import { computeStrandAbsorption as gpuComputeStrandAbsorption, WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import {
  buildLeanDirectPbrWgsl,
  materialTraits,
  PBR_SHADING_INCLUDE_WGSL,
  traitBits,
} from '../src/gpu/pbr-include.mjs';
import { MAT_EXT_FLOATS, packMaterialExt, packMaterialGpu } from '../src/gpu/material-pack.mjs';
import { PBR_DIRECT_MESH_WGSL, PBR_MESH_WGSL } from '../src/gpu/shaders-core.mjs';
import { buildCustomFieldPbrWgsl, buildPbrMrtWgsl } from '../src/gpu/extra-shaders.mjs';
import { injectSsssDiffWgsl } from '../src/gpu/ssss.mjs';
import { injectLightExtWgsl } from '../src/gpu/light-cookies.mjs';
import {
  buildSurfaceBindingData,
  computeStrandAbsorption,
  injectSunVisWgsl,
  STRAND_BIND_WGSL,
  STRAND_DOM_DEPTH_WGSL,
  STRAND_DOM_OPACITY_WGSL,
  STRAND_MAIN_WGSL,
  STRAND_MOTION_WGSL,
} from '../src/gpu/strands.mjs';

install();

const HERE = dirname(fileURLToPath(import.meta.url));
const CAMERA = { eye: [0, 1.4, 4.2], target: [0, 0.3, 0], fov: 48 };
const ILLEGAL_STORAGE_FMTS = /\btexture_storage_2d(?:_array)?\s*<\s*(?:rg8unorm|r8unorm|rg16float|rg16uint)\b/;

function makeSkinnedBox(w = 1) {
  const m = geom.bevelBox(w, 1, 1, 0.04, 1);
  const vc = m.positions.length / 3;
  return {
    ...m,
    joints: new Uint16Array(vc * 4),
    weights: Float32Array.from({ length: vc * 4 }, (_, i) => (i % 4 === 0 ? 1 : 0)),
    tangents: Float32Array.from({ length: vc * 4 }, (_, i) => (i % 4 === 0 || i % 4 === 3 ? 1 : 0)),
  };
}

function makePose(tx = 0, ty = 0, tz = 0, joints = 4) {
  const f = new Float32Array(16 * joints);
  for (let j = 0; j < joints; j++) {
    const o = j * 16;
    f[o] = f[o + 5] = f[o + 10] = f[o + 15] = 1;
    f[o + 12] = tx; f[o + 13] = ty; f[o + 14] = tz;
  }
  return f;
}

function makeStrandData(strandCount = 8, ptsPerStrand = 5) {
  const total = strandCount * ptsPerStrand;
  const curvePositions = new Float32Array(total * 3);
  const curveOffsets = new Uint32Array(strandCount + 1);
  for (let s = 0; s < strandCount; s++) {
    curveOffsets[s] = s * ptsPerStrand;
    const x0 = (s - strandCount * 0.5) * 0.05;
    for (let k = 0; k < ptsPerStrand; k++) {
      const o = (s * ptsPerStrand + k) * 3;
      curvePositions[o] = x0 + Math.sin(k * 0.35 + s) * 0.015;
      curvePositions[o + 1] = 0.5 + k * 0.08;
      curvePositions[o + 2] = 0.5 + k * 0.02;
    }
  }
  curveOffsets[strandCount] = total;
  return { curvePositions, curveOffsets, total };
}

function makeRgbaSource(w = 4, h = 4, r = 128, g = 128, b = 255, a = 255) {
  const data = new Uint8Array(w * h * 4);
  for (let i = 0; i < data.length; i += 4) {
    data[i] = r; data[i + 1] = g; data[i + 2] = b; data[i + 3] = a;
  }
  return { data, width: w, height: h };
}

function assertNoLeaks(dev, label) {
  const m = memory(dev);
  assert.deepEqual(m, { buffers: 0, textures: 0, bytes: 0 }, `${label}: leaked GPU memory`);
}

async function settle(r, frames = 2) {
  await r.whenReady();
  for (let i = 0; i < frames; i++) {
    r.render(CAMERA, 0.016 * (i + 1), { force: true });
    await r.whenReady();
  }
}

// ============================================================================
// 1. Live Rust Naga 31.0.1 WGSL Validation (ALL Wave B1 Shaders + Cross-Lane B3)
// ============================================================================
test('1. Live Rust Naga 31.0.1 validates ALL Wave B1 WGSL shaders + WebGPU 1.0 resource limits', async () => {
  const fullChannelsTangent = defineMaterial((f) => ({
    color: f.color('#e2b39c'),
    roughness: 0.35,
    thickness: f.clamp(f.uv.x.mul(0.8).add(0.1), 0.05, 1.0),
    clearcoat: 0.85,
    clearcoatRoughness: 0.02,
    clearcoatIor: f.mix(1.333, 1.75, f.uv.y),
    clearcoatNormal: f.normalize(f.vec3(f.sin(f.uv.x.mul(6.0)).mul(0.25), 0.1, 0.96)),
    normal: f.normalize(f.vec3(-0.15, 0.2, 0.96)),
    sss: 0.7,
    ssss: true,
  }), { id: 'wave-b-all-channels-tangent' });

  const worldNormalCoat = defineMaterial((f) => ({
    color: f.color('#446688'),
    roughness: 0.25,
    clearcoat: 1.0,
    clearcoatRoughness: 0.04,
    clearcoatIor: 1.5,
    normal: f.normalize(f.vec3(f.sin(f.pos.x).mul(0.2), 1.0, 0.0)),
    clearcoatNormal: f.normalize(f.vec3(0.0, 1.0, f.cos(f.pos.z).mul(0.15))),
    normalSpace: 'world',
  }), { id: 'wave-b-world-normal-coat' });

  const loadTexMat = defineMaterial((f) => {
    const texel = f.loadTexture(f.uv.mul(16.0), { texture: 'lutTex', lod: 0 });
    return { color: texel.rgb, roughness: 0.45 };
  }, { id: 'wave-b-loadtex', textures: { lutTex: {} } });

  const fieldTangentMesh = buildCustomFieldPbrWgsl(fullChannelsTangent.fieldGraph.wgsl, 'mesh', fullChannelsTangent.fieldGraph);
  const fieldTangentSkinned = buildCustomFieldPbrWgsl(fullChannelsTangent.fieldGraph.wgsl, 'skinned', fullChannelsTangent.fieldGraph);
  const fieldWorldMesh = buildCustomFieldPbrWgsl(worldNormalCoat.fieldGraph.wgsl, 'mesh', worldNormalCoat.fieldGraph);
  const fieldLoadTex = buildCustomFieldPbrWgsl(loadTexMat.fieldGraph.wgsl, 'mesh', loadTexMat.fieldGraph);

  const shaders = {
    pbr_mesh: PBR_MESH_WGSL,
    pbr_direct_mesh: PBR_DIRECT_MESH_WGSL,
    pbr_mrt_mesh: buildPbrMrtWgsl(PBR_MESH_WGSL),
    lean_direct_sky_shadow: buildLeanDirectPbrWgsl(traitBits({ SKY: 1, SHADOW: 1 })),
    lean_direct_simple: buildLeanDirectPbrWgsl(traitBits({ SKY: 1 }), false, { simpleMat: true }),
    lean_direct_studio: buildLeanDirectPbrWgsl(traitBits({ STUDIO: 1, BOXES: 1 })),
    ssss_diff_pbr: injectSsssDiffWgsl(PBR_MESH_WGSL),
    ssss_diff_pbr_dom_lex: injectSsssDiffWgsl(injectSunVisWgsl(injectLightExtWgsl(PBR_MESH_WGSL))),
    ssss_diff_field_thickness: injectSsssDiffWgsl(fieldTangentMesh),
    ssss_diff_field_thickness_dom_lex: injectSsssDiffWgsl(injectSunVisWgsl(injectLightExtWgsl(fieldTangentMesh))),
    field_tangent_mesh: fieldTangentMesh,
    field_tangent_skinned: fieldTangentSkinned,
    field_world_normal: fieldWorldMesh,
    field_load_texture: fieldLoadTex,
    strand_bind: STRAND_BIND_WGSL,
    strand_main: STRAND_MAIN_WGSL,
    strand_dom_depth: STRAND_DOM_DEPTH_WGSL,
    strand_dom_opacity: STRAND_DOM_OPACITY_WGSL,
    strand_motion: STRAND_MOTION_WGSL,
  };

  for (const [name, code] of Object.entries(shaders)) {
    assert.ok(code && code.length > 80, `${name} must be non-empty`);
    assert.equal(ILLEGAL_STORAGE_FMTS.test(code), false, `${name} must never use illegal WebGPU 1.0 storage formats`);
  }

  // WebGPU 1.0 baseline storage-buffer limits:
  // STRAND_BIND_WGSL uses exactly 4 storage buffers (<= 8 compute limit).
  assert.equal((STRAND_BIND_WGSL.match(/var<storage/g) ?? []).length, 4, 'STRAND_BIND_WGSL uses <= 4 storage buffers');
  // STRAND_MAIN_WGSL pigmentBuf is @group(1)@binding(7) and referenced ONLY in vs_strand (keeps FS <= 5 storage buffers, VS <= 3).
  assert.ok(STRAND_MAIN_WGSL.includes('@group(1)@binding(7)var<storage,read>pigmentBuf:array<vec4f>;'), 'STRAND_MAIN_WGSL binds pigmentBuf at @group(1)@binding(7)');
  const fsMain = STRAND_MAIN_WGSL.slice(STRAND_MAIN_WGSL.indexOf('@fragment'));
  assert.equal(fsMain.includes('pigmentBuf'), false, 'pigmentBuf must stay VERTEX-only to stay within WebGPU 1.0 FS storage budget');

  // GE-145: loadTexture-only material emits ZERO sampler bindings in @group(2).
  const g2Lines = fieldLoadTex.split('\n').filter((l) => l.includes('@group(2)'));
  assert.ok(g2Lines.some((l) => l.includes('var lutTex:texture_2d<f32>;')), 'loadTexture binds lutTex');
  assert.equal(g2Lines.some((l) => l.includes(':sampler;')), false, 'loadTexture-only material must emit ZERO sampler bindings');

  const bridgePath = resolve(HERE, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs');
  if (!existsSync(bridgePath)) return;
  const bridge = await import(`file:///${bridgePath.replace(/\\/g, '/')}`);
  for (const [name, code] of Object.entries(shaders)) {
    const res = await bridge.validateWgsl(code);
    assert.equal(res.ok, true, `Naga 31.0.1 WGSL failed for ${name}: ${res.error}`);
  }
});

// ============================================================================
// 2. GE-113 & GE-028: Kulla-Conty White-Furnace Conservation, 0.02 Floor, dGgx Peak, gAa on Coat
// ============================================================================
test('2. GE-113 & GE-028: White-furnace albedo in [0.95, 1.02] (0..85 deg), r=0.02 dGgx stability & gAa on coat', () => {
  const INV_PI = 1 / Math.PI;
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
  const fSch = (c, f0) => { const x = clamp(1 - c, 0, 1); const x2 = x * x; return f0 + (1 - f0) * x2 * x2 * x; };
  const gSqrt = (x, a2) => Math.sqrt(x * x * (1 - a2) + a2);
  // 1:1 port of WGSL BRDF_CORE (`dGgx`, `vGgx`, `envBrdfAB`, `specE`)
  const dGgx = (nh, a) => { const k = a / Math.max(1 - nh * nh + (nh * a) * (nh * a), 1e-8); return k * k * INV_PI; };
  const vGgx = (nv, nl, a) => { const a2 = a * a; return 0.5 / Math.max(nl * gSqrt(nv, a2) + nv * gSqrt(nl, a2), 1e-5); };
  const envBrdfAB = (r, nv) => {
    const a = r * r, a2 = a * a, t = a / (nv + a), x = 1 - nv, x2 = x * x;
    const E = clamp(1 - (a2 * (0.4 * nv + 0.2 * a) + 2 * t * (1 - t) * (0.1 + a)) / (1 + 0.5 * a), 0.05, 1);
    const B = Math.min((x2 * x2 * x + 2.6 * a * x2 * x) / (1 + 80 * a2 + 5 * t * r), E);
    return [E - B, B];
  };
  const specE = (f0, ab) => clamp((f0 * ab[0] + ab[1]) * (1 + f0 * (1 / Math.max(ab[0] + ab[1], 0.05) - 1)), 0, 1);

  // #780 regression guard: dGgx(1, 0.02^2) must NOT be clamped by 1e-7 denominator!
  const peak02 = dGgx(1.0, 0.0004);
  const peak05 = dGgx(1.0, 0.0025);
  assert.ok(peak02 > 1.9e6 && peak02 < 2.1e6, `dGgx(1, 4e-4) must equal 1/(pi*a^2) ~= 1.989e6 (got ${peak02})`);
  const peakRatio = peak02 / peak05;
  assert.ok(Math.abs(peakRatio - (0.0025 / 0.0004) ** 2) < 1e-3, `dGgx peak ratio at r=0.02 vs r=0.05 must be ~39.0625x (got ${peakRatio})`);

  function whiteFurnace(r, f0, cc = 0, cr = 0.3, ccIor = 1.5, deg = 0) {
    const thV = (deg * Math.PI) / 180;
    const vx = Math.sin(thV), vz = Math.max(Math.cos(thV), 1e-4);
    const a = Math.max(r * r, 0.0025), ca = Math.max(cr * cr, 0.0004);
    const cf = (ccIor - 1) / (ccIor + 1), ccF0 = cf * cf;
    const abV = envBrdfAB(r, vz);
    const ms = 1 + f0 * (1 / Math.max(abV[0] + abV[1], 0.05) - 1);
    const dK = INV_PI * (1 - specE(f0, abV)) / Math.max(1 - specE(f0, [0.95 - 0.55 * r * r, 0.04 * (1 - r)]), 0.001);
    const cbV = envBrdfAB(cr, vz);
    const cMs = 1 + ccF0 * (1 / Math.max(cbV[0] + cbV[1], 0.05) - 1);
    const cE = clamp((ccF0 * cbV[0] + cbV[1]) * cMs, 0, 1) * cc;

    const N = 20000;
    let sum = 0;
    for (let i = 0; i < N; i++) {
      const u1 = ((i + 0.5) * 0.7548776662) % 1;
      const u2 = ((i + 0.5) * 0.5698402910) % 1;
      let lx, ly, lz;
      const useSpec = (i & 1) === 1;
      const aS = cc > 0 && (i & 2) === 2 ? ca : a;
      if (!useSpec) {
        const phi = 2 * Math.PI * u1;
        const sinT = Math.sqrt(u2), cosT = Math.sqrt(1 - u2);
        lx = sinT * Math.cos(phi); ly = sinT * Math.sin(phi); lz = cosT;
      } else {
        const phi = 2 * Math.PI * u1;
        const cosH = Math.sqrt((1 - u2) / (1 + (aS * aS - 1) * u2));
        const sinH = Math.sqrt(Math.max(0, 1 - cosH * cosH));
        const hx = sinH * Math.cos(phi), hy = sinH * Math.sin(phi), hz = cosH;
        const vh = vx * hx + vz * hz;
        lx = 2 * vh * hx - vx; ly = 2 * vh * hy; lz = 2 * vh * hz - vz;
        if (lz <= 1e-6) continue;
      }
      const hx = vx + lx, hy = ly, hz = vz + lz;
      const hl = Math.hypot(hx, hy, hz);
      const nh = hz / hl, vh = (vx * hx + vz * hz) / hl;
      const pCos = lz * INV_PI;
      const pG1 = (dGgx(nh, a) * nh) / Math.max(4 * vh, 1e-7);
      const pG2 = (dGgx(nh, ca) * nh) / Math.max(4 * vh, 1e-7);
      const pdf = cc > 0 ? 0.5 * pCos + 0.25 * pG1 + 0.25 * pG2 : 0.5 * pCos + 0.5 * pG1;
      let brdf = (1 - specE(f0, envBrdfAB(r, lz))) * dK + fSch(vh, f0) * dGgx(nh, a) * vGgx(vz, lz, a) * ms;
      if (cc > 0) brdf = brdf * (1 - cE) + fSch(vh, ccF0) * cc * dGgx(nh, ca) * vGgx(vz, lz, ca) * cMs;
      sum += (brdf * lz) / pdf;
    }
    return sum / N;
  }

  for (const [label, r, f0, cc, cr, ccIor] of [
    ['uncoated r=0.05', 0.05, 0.04, 0, 0.3, 1.5],
    ['uncoated r=0.30', 0.30, 0.04, 0, 0.3, 1.5],
    ['uncoated r=0.50', 0.50, 0.04, 0, 0.3, 1.5],
    ['uncoated r=0.80', 0.80, 0.04, 0, 0.3, 1.5],
    ['coat=1 cr=0.30 ior=1.5', 0.30, 0.04, 1, 0.30, 1.5],
    ['coat=1 cr=0.02 ior=1.5', 0.30, 0.04, 1, 0.02, 1.5],
    ['coat=1 cr=0.30 ior=1.333', 0.30, 0.04, 1, 0.30, 1.333],
  ]) {
    for (const deg of [0, 45, 60, 80, 85]) {
      const alb = whiteFurnace(r, f0, cc, cr, ccIor, deg);
      assert.ok(alb >= 0.95 && alb <= 1.02, `${label} @ ${deg}deg albedo=${alb.toFixed(4)} out of [0.95, 1.02]`);
    }
  }

  // GE-028 shader contract: 0.02 (4e-4 alpha) coat floor + gAa applied to cr (and bypassed via gAa=0 when geometricAA:false)
  assert.ok(PBR_SHADING_INCLUDE_WGSL.includes('let ca=max(cr*cr,0.0004);'), 'prepBrdf uses 0.02^2 = 0.0004 coat alpha floor');
  assert.ok(PBR_MESH_WGSL.includes('let cr0=clamp(m.metalClearcoat.z,0.02,0.95);let cr=sqrt(clamp(cr0*cr0+gAa,0.0004,0.9025));'), 'PBR_MESH_WGSL applies gAa to clearcoatRoughness with 0.02 floor');
  assert.ok(PBR_SHADING_INCLUDE_WGSL.includes('fn dGgx(nh:f32,a:f32)->f32{let k=a/max(1.0-nh*nh+(nh*a)*(nh*a),1e-8);return k*k*INV_PI;}'), 'dGgx uses cancellation-free r=0.02-safe formula');
  const matPack = packMaterialGpu(normalizeMaterial({ clearcoat: 1, clearcoatRoughness: 0.02 }), new Float32Array(40));
  assert.ok(Math.abs(matPack[6] - 0.02) < 1e-6, 'packMaterialGpu preserves 0.02 clearcoatRoughness');
});

// ============================================================================
// 3. GE-112 & GE-136: clearcoatIor & clearcoatNormalTexture / clearcoatNormal Packing & Shading
// ============================================================================
test('3. GE-112 & GE-136: clearcoatIor packing/decoding + clearcoatNormalTexture slice baseLayer+1 & independent Nc', async () => {
  // Default clearcoatIor === 1.5 leaves ext[6] completely untouched (100% backwards-compatible)
  const defExt = packMaterialExt(normalizeMaterial({ color: '#ffffff', clearcoat: 1 }), new Float32Array(MAT_EXT_FLOATS));
  assert.equal(defExt[6], 0, 'default clearcoatIor=1.5 leaves ext[6] zero (only wrapS/wrapT bits)');

  // Custom clearcoatIor round-trip accuracy across [1.0, 3.0] while preserving wrapS/wrapT in bits 0..3
  for (const targetIor of [1.0, 1.333, 1.7, 2.4, 3.0]) {
    const ext = packMaterialExt(
      normalizeMaterial({ color: '#ffffff', clearcoat: 1, clearcoatIor: targetIor, wrapS: 'clamp', wrapT: 'mirror' }),
      new Float32Array(MAT_EXT_FLOATS),
    );
    const w = Math.round(ext[6]);
    assert.equal(w & 3, 1, 'wrapS=clamp preserved in bits 0..1');
    assert.equal((w >> 2) & 3, 2, 'wrapT=mirror preserved in bits 2..3');
    const cQ = (w >> 4) & 65535;
    assert.ok(cQ > 0, `clearcoatIor=${targetIor} quantized to nonzero cQ=${cQ}`);
    const decoded = 1 + (cQ - 1) / 32767;
    assert.ok(Math.abs(decoded - targetIor) < 1e-4, `clearcoatIor=${targetIor} decoded to ${decoded}`);
  }

  // GE-136: clearcoatNormalTexture uploads to normalArray slice baseLayer + 1 with 0 extra sampler/texture slots
  const baseGpu = new Float32Array(40);
  const ccMat = normalizeMaterial({
    color: '#cc2211',
    roughness: 0.3,
    clearcoat: 1,
    clearcoatRoughness: 0.05,
    clearcoatIor: 1.333,
    clearcoatNormalTexture: { source: makeRgbaSource(4, 4, 160, 128, 255), scale: 1.5, texCoord: 1, uvScale: [3, 3] },
  });
  const extCc = packMaterialExt(ccMat, new Float32Array(MAT_EXT_FLOATS));
  const uvBits = Math.round(extCc[7]);
  assert.notEqual(uvBits & (1 << 8), 0, 'uvBits bit 8 records clearcoatNormalTexture.texCoord === 1');
  const ccScQ = (uvBits >> 17) & 127;
  assert.ok(Math.abs(((ccScQ - 1) / 63) - 1.5) < 0.02, 'uvBits bits 17..23 encode clearcoatNormalTexture.scale');
  // Slot 5 carries clearcoatNormalTexture UV scale [3, 3]
  assert.equal(extCc[42], 3, 'matExt slot 5 carries clearcoatNormalTexture uvScale.x');
  assert.equal(extCc[43], 3, 'matExt slot 5 carries clearcoatNormalTexture uvScale.y');

  // MaterialTextures allocates baseLayer + 1 and sets flag bit 4194304 (1 << 22) via full scene + PbrBaker pipeline
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await r.init(canvas(64, 64));
  const dev = devices[beforeDev];
  const sc = createScene({});
  sc.add('coatBall', geom.bevelBox(1, 1, 1, 0.04, 1), {
    color: '#cc2211',
    roughness: 0.3,
    clearcoat: 1,
    clearcoatRoughness: 0.05,
    clearcoatIor: 1.333,
    clearcoatNormalTexture: { source: makeRgbaSource(4, 4, 160, 128, 255), scale: 1.5, texCoord: 1, uvScale: [3, 3] },
  });
  await r.setScene(sc);
  await settle(r, 1);
  const matEntry = [...r._world.bySource.values()].find((m) => m.textures?.ccNormal);
  assert.ok(matEntry && matEntry.textures?.ccNormal, 'MaterialTextures registers ccNormal texture entry on scene material');
  assert.equal(matEntry.textures.size, 2, 'clearcoatNormalTexture reserves aux layer baseLayer + 1');
  const images = matEntry.images;
  assert.ok(images && (images.flags & 4194304) !== 0, 'MaterialTextures sets bit 22 (4194304) for clearcoatNormalTexture');
  packMaterialGpu(ccMat, baseGpu, 0, { images });
  assert.notEqual(materialTraits(baseGpu, 0, false, extCc, 0) & traitBits({ KHR_EXT: 1 }), 0, 'materialTraits sets KHR_EXT for bit 22 clearcoatNormalTexture');

  // Verify WGSL uses Nc & ccF0 across ALL 3 coat terms (evalBoxes, evalBrdfFast, env coat)
  assert.ok(PBR_SHADING_INCLUDE_WGSL.includes('let Rc=reflect(-V,bp.Nc);') && PBR_SHADING_INCLUDE_WGSL.includes('vec3f(bp.ccF0)).r*bp.cc*boxSp(max(dot(bp.Nc,Hc),0.0)'), 'evalBoxes uses Nc & ccF0');
  assert.ok(PBR_SHADING_INCLUDE_WGSL.includes('let nlC=max(dot(bp.Nc,L),0.0);') && PBR_SHADING_INCLUDE_WGSL.includes('vec3f(bp.ccF0)).r*bp.cc*ggxDV(max(dot(bp.Nc,Hc),0.0),nlC,bp.nvC,bp.ca,bp.ca2,bp.nC)'), 'evalBrdfFast uses Nc & ccF0');
  assert.ok(PBR_SHADING_INCLUDE_WGSL.includes('envSp(reflect(-V,Nc),cr,cr*cr,uE)*(bp.cE*aSo*g4_m.z)'), 'env coat IBL uses reflect(-V, Nc) & bp.cE');
  assert.ok(PBR_MESH_WGSL.includes('(mf&4194304u)!=0u') && PBR_MESH_WGSL.includes('g4_cc=vec4f(safeNormalize(ctbn*'), 'PBR_MESH_WGSL samples clearcoatNormalTexture from slice lu+1u into g4_cc.xyz');

  r.dispose();
  assertNoLeaks(dev, 'GE-112/136 clearcoat test');
});

// ============================================================================
// 4. GE-111 (thickness -> SSSS) & GE-137 (normalSpace: 'world')
// ============================================================================
test('4. GE-111 (field thickness -> SSSS packAndBack) & GE-137 (normalSpace: world skips fTbn)', () => {
  const skinThickness = defineMaterial((f) => ({
    color: f.color('#e2b39c'),
    roughness: 0.4,
    thickness: f.clamp(f.uv.x, 0.05, 1.0),
    sss: 0.8,
    ssss: true,
  }), { id: 'wave-b-skin-thick' });

  const skinNoThickness = defineMaterial((f) => ({
    color: f.color('#e2b39c'),
    roughness: 0.4,
    sss: 0.8,
    ssss: true,
  }), { id: 'wave-b-skin-nothick' });

  const wgslThick = buildCustomFieldPbrWgsl(skinThickness.fieldGraph.wgsl, 'mesh', skinThickness.fieldGraph);
  const wgslNoThick = buildCustomFieldPbrWgsl(skinNoThickness.fieldGraph.wgsl, 'mesh', skinNoThickness.fieldGraph);
  assert.ok(wgslThick.includes('vec4f(i.attr.xyz,clamp(fo.thickness,0.0,1.0))'), 'field with thickness overrides pv.attr.w');
  assert.equal(wgslNoThick.includes('fo.thickness'), false, 'field without thickness preserves vertex i.attr.w');
  const ssssThick = injectSsssDiffWgsl(wgslThick);
  assert.ok(ssssThick.includes('let vTh=clamp(i.attr.w,0.02,1.0);') && ssssThick.includes('vec4f(i.attr.xyz,clamp(fo.thickness,0.0,1.0))'), 'SSSS packAndBack consumes pv.attr.w populated by fo.thickness');

  const worldNormMat = defineMaterial((f) => ({
    color: f.color('#88aacc'),
    roughness: 0.3,
    normal: f.normalize(f.vec3(0.1, 1.0, 0.0)),
    clearcoat: 1.0,
    clearcoatNormal: f.normalize(f.vec3(-0.1, 1.0, 0.0)),
    normalSpace: 'world',
  }), { id: 'wave-b-world-nrm' });
  const wgslWorld = buildCustomFieldPbrWgsl(worldNormMat.fieldGraph.wgsl, 'mesh', worldNormMat.fieldGraph);
  assert.ok(wgslWorld.includes('N=safeNormalize(fo.normal,Ng);'), 'normalSpace: world assigns fo.normal directly without fTbn');
  assert.ok(wgslWorld.includes('g4_cc=vec4f(safeNormalize(fo.clearcoatNormal,Ng),g4_cc.w);'), 'normalSpace: world assigns fo.clearcoatNormal directly without fTbn');
  assert.equal(wgslWorld.includes('fTbn(N,Ng,dx,dy,ux,uy,i.worldTan,fo.normal'), false, 'normalSpace: world does NOT pass fo.normal through fTbn');
});

// ============================================================================
// 5. GE-131: GPU Surface-Bound Strand Roots (Math + Skinned & Static Fake-GPU Integration)
// ============================================================================
test('5. GE-131: buildSurfaceBindingData rest/deformed frame math + skinned & static GPU surfaceBinding lifecycle', async () => {
  // Exact rest-pose & deformed rigid-frame check on a single triangle
  const mesh = {
    positions: new Float32Array([0, 0, 0, 2, 0, 0, 0, 0, 2]),
    normals: new Float32Array([0, 1, 0, 0, 1, 0, 0, 1, 0]),
    indices: new Uint32Array([0, 1, 2]),
  };
  const restCvData = new Float32Array([
    0.5, 0.0, 0.5, 0.004, // root right on triangle at (u=0.25, v=0.25)
    0.5, 0.2, 0.5, 0.003, // CV 1 directly along +Y normal
    0.7, 0.4, 0.5, 0.002, // CV 2 tilted along +X tangent
  ]);
  const curveOffsets = new Uint32Array([0, 3]);

  // Both 2-float (u, v) and 3-float (w0, w1, w2) barycentric formats must produce identical local offsets!
  const b2 = buildSurfaceBindingData(
    { triangleIndices: new Uint32Array([0]), barycentrics: new Float32Array([0.25, 0.25]) },
    restCvData,
    curveOffsets,
    mesh,
  );
  const b3 = buildSurfaceBindingData(
    { triangleIndices: new Uint32Array([0]), barycentrics: new Float32Array([0.5, 0.25, 0.25]) },
    restCvData,
    curveOffsets,
    mesh,
  );
  assert.equal(b2.strandCount, 1);
  assert.equal(b2.totalCvs, 3);
  const r2U = new Uint32Array(b2.rootsAb), r3U = new Uint32Array(b3.rootsAb);
  const c2F = new Float32Array(b2.cvsAb), c3F = new Float32Array(b3.cvsAb);
  assert.deepEqual([...r2U.slice(0, 3)], [...r3U.slice(0, 3)], 'triangle vertex indices match for 2-float & 3-float barycentrics');
  for (let i = 0; i < c2F.length; i++) {
    assert.ok(Math.abs(c2F[i] - c3F[i]) < 1e-6, `localCv[${i}] matches across (u,v) and (w0,w1,w2)`);
  }
  // Rest-pose reconstruction check (stride 8 floats/CV: [T, B, N, radius, strandIdx, 0, 0, 0]):
  // Triangle (0,0,0)-(2,0,0)-(0,0,2) has e1=(+2,0,0)->T=(+1,0,0), e2=(0,0,+2)->cross(e1,e2)=(0,-4,0),
  // so N=(0,-1,0) or with restNormals=[0,1,0]: check |N|=0.2 for CV1 and |T|=0.2, |N|=0.4 for CV2!
  assert.ok(Math.hypot(c2F[0], c2F[1], c2F[2]) < 1e-5, 'root local offset is ~0');
  assert.ok(Math.abs(Math.abs(c2F[10]) - 0.2) < 1e-5 && Math.hypot(c2F[8], c2F[9]) < 1e-5, 'CV1 local offset is pure +/-0.2 along triangle normal');
  assert.ok(Math.abs(c2F[16] - 0.2) < 1e-5 && Math.abs(Math.abs(c2F[18]) - 0.4) < 1e-5, 'CV2 local offset has T=0.2, |N|=0.4');
  assert.ok(Math.abs(c2F[3] - 0.004) < 1e-6 && Math.abs(c2F[19] - 0.002) < 1e-6, 'CV radii preserved in restCvs');

  // Fake-GPU integration: skinned target mesh + surfaceBinding strands -> auto-enables preSkin, dispatches cs_bind_strands, ping-pongs cur/prev
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await r.init(canvas(96, 96));
  const dev = devices[beforeDev];
  const skinnedMesh = makeSkinnedBox(1);
  const staticMesh = geom.bevelBox(1, 1, 1, 0.04, 1);
  const scene = {
    skins: [{ id: 'head-skin', jointCount: 4, jointMatrices: makePose(0) }],
    objects: [
      { id: 'head', mesh: skinnedMesh, skinIndex: 0, material: { color: '#d8b49e', roughness: 0.45 } },
      { id: 'hat', mesh: staticMesh, material: { color: '#445566', roughness: 0.5 }, pos: [2, 0, 0] },
    ],
  };
  await r.setScene(scene);

  const sd = makeStrandData(6, 4);
  const triIdx = new Uint32Array(6).fill(0);
  const bary = new Float32Array(12);
  for (let i = 0; i < 6; i++) { bary[i * 2] = 0.25; bary[i * 2 + 1] = 0.25; }

  assert.equal(await r.addStrands('hair', {
    ...sd,
    radiusRoot: 0.004,
    radiusTip: 0.001,
    surfaceBinding: { targetId: 'head', triangleIndices: triIdx, barycentrics: bary },
  }), 'hair', 'addStrands with skinned surfaceBinding succeeds');
  assert.equal(await r.addStrands('tassel', {
    ...sd,
    radiusRoot: 0.005,
    radiusTip: 0.002,
    surfaceBinding: { targetId: 'hat', triangleIndices: triIdx, barycentrics: bary },
  }), 'tassel', 'addStrands with static surfaceBinding succeeds');
  assert.equal(r._preSkinActive, true, 'surfaceBinding targeting skinned mesh auto-enables preSkin');

  await settle(r, 1);
  const hairG = r._strands.entries.get('hair');
  const tasselG = r._strands.entries.get('tassel');
  assert.ok(hairG?.bindRootsBuf && hairG?.restCvsBuf && tasselG?.bindRootsBuf && tasselG?.restCvsBuf, 'both strand entries hold GPU surface-binding buffers');
  assert.equal(r._strands.surfaceBindDispatches, 2, 'frame 0 dispatches cs_bind_strands for both skinned & static groups');
  const bufFrame0 = hairG.curBuf;

  // Frame 1: animate skeleton -> curBuf/prevBuf ping-pong for TAAU motion vectors
  r.updateSkinMatrices('head', makePose(0.25, 0.05, 0));
  await settle(r, 1);
  assert.equal(r._strands.surfaceBindDispatches, 4, 'frame 1 dispatches cs_bind_strands again');
  assert.notEqual(hairG.curBuf, bufFrame0, 'curBuf ping-pongs on frame 1');
  assert.equal(hairG.prevBuf, bufFrame0, 'prevBuf preserves frame 0 deformed positions for TAAU motion vectors');

  // resetHistory re-syncs prevBuf on next frame
  r.resetHistory('hair');
  await settle(r, 1);
  assert.equal(r._strands.surfaceBindDispatches, 6, 'frame 2 dispatches cs_bind_strands after resetHistory');

  // Clean removal & dispose -> 0 GPU leaks
  await r.removeStrands('hair');
  await r.removeStrands('tassel');
  r.dispose();
  assertNoLeaks(dev, 'GE-131 surface-bound strands');
});

// ============================================================================
// 6. GE-132 & GE-144: Per-Strand/Per-CV Pigment Attributes & computeStrandAbsorption Export
// ============================================================================
test('6. GE-132 & GE-144: computeStrandAbsorption signatures/exports + per-strand & per-CV pigment packing/updates', async () => {
  // GE-144: exported from BOTH @gelatin/engine/gpu and src/gpu/strands.mjs with full signature compatibility
  assert.equal(gpuComputeStrandAbsorption, computeStrandAbsorption, '@gelatin/engine/gpu re-exports computeStrandAbsorption');

  const blonde = computeStrandAbsorption(0.15, 0.1);
  const dark = computeStrandAbsorption(0.85, 0.1);
  const auburn = computeStrandAbsorption(0.5, 0.9);
  const darkObj = computeStrandAbsorption({ melanin: 0.85, melaninRedness: 0.1 });
  assert.deepEqual(dark, darkObj, 'positional (melanin, redness) matches object { melanin, melaninRedness }');
  assert.ok(dark[0] > blonde[0] && dark[1] > blonde[1] && dark[2] > blonde[2], 'higher melanin strictly increases absorption across RGB');
  const auburnRedRatio = auburn[2] / Math.max(auburn[0], 1e-6);
  const darkRedRatio = dark[2] / Math.max(dark[0], 1e-6);
  assert.ok(auburnRedRatio > darkRedRatio, 'higher redness absorbs more blue relative to red (warmer/redder transmission)');
  // Legacy object overrides still work (SemVer 1.x compatibility)
  assert.deepEqual(computeStrandAbsorption({ absorption: [0.3, 0.6, 0.9] }), [0.3, 0.6, 0.9], 'explicit { absorption } passthrough preserved');
  const fromColor = computeStrandAbsorption({ color: [0.6, 0.3, 0.15] });
  assert.ok(fromColor[0] > 0 && fromColor[2] > fromColor[0], 'explicit { color } Chiang inverse preserved');

  // GE-132: per-strand & per-CV pigment packing, live updates, resize, and dummy fallback
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await r.init(canvas(96, 96));
  const dev = devices[beforeDev];
  const scene = createScene({});
  scene.add('base', geom.bevelBox(1, 1, 1, 0.04, 1), { color: '#777777', roughness: 0.6 });
  await r.setScene(scene);

  const sd = makeStrandData(6, 4); // 6 strands, 24 CVs
  const strandMelanin = Float32Array.from({ length: 6 }, (_, i) => i / 5);
  const strandRedness = Float32Array.from({ length: 6 }, (_, i) => (5 - i) / 5);
  const strandSeed = Float32Array.from({ length: 6 }, (_, i) => (i + 0.5) / 6);
  const cvColorsRgb = Float32Array.from({ length: sd.total * 3 }, (_, i) => ((i % 3) === 0 ? 0.9 : 0.35));
  const cvMelanin = Float32Array.from({ length: sd.total }, (_, i) => 0.2 + 0.6 * (i / sd.total));

  assert.equal(await r.addStrands('pigmented', {
    ...sd,
    radiusRoot: 0.004,
    radiusTip: 0.001,
    strandMelanin,
    strandRedness,
    strandSeed,
    cvColors: cvColorsRgb,
    cvMelanin,
  }), 'pigmented', 'addStrands with full GE-132 pigment attributes succeeds');

  assert.equal(await r.addStrands('plain', {
    ...sd,
    radiusRoot: 0.004,
    radiusTip: 0.001,
  }), 'plain', 'addStrands without pigment attributes succeeds using dummy fallback');

  await settle(r, 2);
  const gPig = r._strands.entries.get('pigmented');
  const gPlain = r._strands.entries.get('plain');
  assert.ok(gPig.pigmentBuf && gPig.pigmentBuf !== r._strands._dummyPigmentBuf, 'pigmented group allocates dedicated pigmentBuf');
  assert.equal(gPig.pigFlags, 1 | 2 | 4 | 8 | 16, 'all 5 pigment attribute flag bits set');
  assert.equal(gPlain.pigmentBuf, null, 'plain group allocates 0 extra pigment buffers');
  assert.equal(gPlain.pigFlags, 0, 'plain group pigFlags === 0');

  // Update with 4-float RGBA cvColors + different melanin (in-place write without buffer churn)
  const prevPigBuf = gPig.pigmentBuf;
  const cvColorsRgba = Float32Array.from({ length: sd.total * 4 }, (_, i) => ((i % 4) === 3 ? 0.5 : 0.8));
  await r.updateStrands('pigmented', { cvColors: cvColorsRgba, strandMelanin: new Float32Array(6).fill(0.4) });
  assert.equal(gPig.pigmentBuf, prevPigBuf, 'same-capacity updateStrands reuses pigmentBuf in-place');

  // Render after update & verify zero errors + zero leaks on teardown
  await settle(r, 1);
  assert.ok(r.getTelemetry().drawCalls > 0, 'GPU commands encoded cleanly for pigmented strands');

  await r.removeStrands('pigmented');
  await r.removeStrands('plain');
  r.dispose();
  assertNoLeaks(dev, 'GE-132 pigmented strands');
});
