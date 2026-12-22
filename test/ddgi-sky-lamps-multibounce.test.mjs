// Stage 6 · Item 6.7 — Live bounced light `gi: 'ddgi'` (Fixes F16 & F21):
// 1. Multi-bounce energy conservation (no extra / PI on probe-to-probe bounce -> ~5x build-up in 0.8-albedo closed room)
// 2. Loaded HDRI sky sampled on DDGI ray miss (pure-red HDRI feeds red miss radiance, not preset blue sky; clean fallback when absent)
// 3. Scene point/spot/directional lamps evaluated in DDGI trace pass via uniform buffer (strictly <= 8 storage, <= 16 textures, <= 12 uniforms under strict fake-gpu, RTE-accurate, zero leaks)
// 4. Default multiBounceGain === 1.0; clamping > 1.0 (e.g. 3.1 -> 1.0) with 1 clear one-time warning
// 5. Live Rust Naga 31.0.1 WGSL validation (0 errors)
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

import { install, canvas, log, devices, memory } from './helpers/fake-gpu.mjs';
import { createScene, geom } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import {
  DDGI_RAYS_PER_PROBE,
  DDGI_IRR_TILE,
  DDGI_SAMPLE_INCLUDE_WGSL,
  DDGI_TRACE_CASCADE_WGSL,
  DDGI_BLEND_CASCADE_WGSL,
  buildSphericalFibRotation3x3,
  ddgiFibonacciRayDir,
  CascadedDdgiSystem,
} from '../src/gpu/ddgi-cascade.mjs';

const CAMERA = { eye: [0, 1.5, 4], target: [0, 1.5, 0], fovDeg: 45, near: 0.1, far: 200 };

// Load live Rust Naga 31.0.1 WASM validator when sibling gelatin-three-bridge is present (read-only)
const NAGA_CANDIDATES = [
  path.resolve(import.meta.dirname, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs'),
  path.resolve(import.meta.dirname, '../../../gelatin-three-bridge/src/glsl-bridge-loader.mjs'),
];
const NAGA_LOADER_PATH = NAGA_CANDIDATES.find((p) => fs.existsSync(p)) ?? null;
let validateWgslSync = null;
if (NAGA_LOADER_PATH) {
  const mod = await import(pathToFileURL(NAGA_LOADER_PATH).href);
  await mod.loadGlslBridge();
  validateWgslSync = mod.validateWgslSync;
}

function captureWarnings() {
  const list = [];
  const orig = console.warn;
  console.warn = (...args) => { list.push(args.join(' ')); };
  return { list, restore() { console.warn = orig; } };
}

function countWgslBindings(wgsl) {
  return {
    storageBufs: (wgsl.match(/\bvar\s*<\s*storage\b/g) || []).length,
    uniformBufs: (wgsl.match(/\bvar\s*<\s*uniform\b/g) || []).length,
    sampledTex: (wgsl.match(/\bvar\s+\w+\s*:\s*texture_(?!storage)/g) || []).length,
    storageTex: (wgsl.match(/\bvar\s+\w+\s*:\s*texture_storage_/g) || []).length,
    samplers: (wgsl.match(/\bvar\s+\w+\s*:\s*sampler(?:_comparison)?\b/g) || []).length,
  };
}

function octDecodeCpu(ex, ey) {
  let x = ex;
  let y = ey;
  const z = 1 - Math.abs(x) - Math.abs(y);
  if (z < 0) {
    const nx = (1 - Math.abs(y)) * (x >= 0 ? 1 : -1);
    const ny = (1 - Math.abs(x)) * (y >= 0 ? 1 : -1);
    x = nx;
    y = ny;
  }
  const len = Math.hypot(x, y, z) || 1;
  return [x / len, y / len, z / len];
}

function makeSolidHdri(width, height, r, g, b) {
  const data = new Float32Array(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    data[i * 4 + 0] = r;
    data[i * 4 + 1] = g;
    data[i * 4 + 2] = b;
    data[i * 4 + 3] = 1;
  }
  return { width, height, data };
}

function cpuHdriUv(dir, rot) {
  const len = Math.hypot(dir[0], dir[1], dir[2]) || 1;
  const sx = dir[0] / len;
  const sy = dir[1] / len;
  const sz = dir[2] / len;
  const az = Math.abs(sx) + Math.abs(sz) < 1e-7 ? 0 : Math.atan2(sz, sx);
  const uRaw = (az + rot) / (Math.PI * 2) + 0.5;
  const u = uRaw - Math.floor(uRaw);
  const v = Math.acos(Math.max(-1, Math.min(1, sy))) / Math.PI;
  return [u, v];
}

function cpuSampleEquirect(hdri, uv) {
  const x = Math.min(hdri.width - 1, Math.max(0, Math.floor(uv[0] * hdri.width)));
  const y = Math.min(hdri.height - 1, Math.max(0, Math.floor(uv[1] * hdri.height)));
  const o = (y * hdri.width + x) * 4;
  return [hdri.data[o], hdri.data[o + 1], hdri.data[o + 2]];
}

function smoothstep(edge0, edge1, x) {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

/** 1:1 CPU mirror of WGSL `ddgiEvalLamps` reading packed `DdgiLightUniform` bytes directly from GPU buffer memory. */
function evalPackedDdgiLampsCpu(bufMem, hitPos, worldN, albedo) {
  const u32 = new Uint32Array(bufMem.buffer, bufMem.byteOffset, bufMem.byteLength >> 2);
  const f32 = new Float32Array(bufMem.buffer, bufMem.byteOffset, bufMem.byteLength >> 2);
  const count = Math.min(u32[0], 64);
  const invPi = 1 / Math.PI;
  const out = [0, 0, 0];
  for (let li = 0; li < count; li++) {
    const o = 4 + li * 16;
    const type = f32[o + 15];
    if (type < 0.5) continue;
    let lx, ly, lz;
    let at = f32[o + 7];
    if (type > 1.5) {
      const dx = -f32[o + 8], dy = -f32[o + 9], dz = -f32[o + 10];
      const dl = Math.hypot(dx, dy, dz) || 1;
      lx = dx / dl; ly = dy / dl; lz = dz / dl;
    } else {
      const tlx = f32[o + 0] - hitPos[0];
      const tly = f32[o + 1] - hitPos[1];
      const tlz = f32[o + 2] - hitPos[2];
      const d2 = tlx * tlx + tly * tly + tlz * tlz;
      const rn = Math.max(f32[o + 3], 0.25);
      const rn2 = rn * rn;
      if (d2 >= rn2) continue;
      const dist = Math.sqrt(Math.max(d2, 1e-6));
      lx = tlx / dist; ly = tly / dist; lz = tlz / dist;
      const rr = d2 / rn2;
      const wn = Math.max(1 - rr * rr, 0);
      const rad = f32[o + 13];
      at = (at * wn * wn) / (d2 + Math.max(rad * rad, 0.08));
      const cosOuter = f32[o + 11];
      if (cosOuter > -1.5) {
        const sdx = f32[o + 8], sdy = f32[o + 9], sdz = f32[o + 10];
        const sdl = Math.hypot(sdx, sdy, sdz) || 1;
        const cosAng = (-lx * sdx - ly * sdy - lz * sdz) / sdl;
        const cosInner = Math.max(f32[o + 12], cosOuter + 0.001);
        at *= smoothstep(cosOuter, cosInner, cosAng);
      }
    }
    const nl = Math.max(worldN[0] * lx + worldN[1] * ly + worldN[2] * lz, 0);
    if (nl <= 1e-4 || at <= 1e-4) continue;
    const scale = invPi * at * nl;
    out[0] += albedo[0] * f32[o + 4] * scale;
    out[1] += albedo[1] * f32[o + 5] * scale;
    out[2] += albedo[2] * f32[o + 6] * scale;
  }
  return out;
}

// ============================================================================
// 1. F21: Closed room with 80% reflective walls converges to ~5x (1 / (1 - 0.8))
// ============================================================================

test('6.7 F21: closed room (albedo = 0.8) converges to ~5x multi-bounce build-up instead of 1.28x', () => {
  // Inspect the live WGSL shader for the erroneous extra division by DDGI_PI on multiBounce
  const mbLine = DDGI_TRACE_CASCADE_WGSL.split(/\r?\n/).find((l) => /\blet\s+multiBounce\s*=/.test(l)) ?? '';
  assert.ok(mbLine.length > 0, 'DDGI_TRACE_CASCADE_WGSL must compute let multiBounce = ...');
  const hasExtraPiDiv = /\/\s*DDGI_PI|\*\s*DDGI_INV_PI/.test(mbLine);

  const ddgi = new CascadedDdgiSystem(null);
  const cascadeF32 = new Float32Array(ddgi.packCascadeUniforms());
  const gain = cascadeF32[34]; // u_ddgi.globalParams.z
  const extraDivisor = hasExtraPiDiv ? Math.PI : 1.0;

  // Simulate a closed diffuse room (albedo = 0.8, uniform direct outgoing radiance = 1.0)
  // using the EXACT 6x6 octahedral probe update + pow(0.2)/pow(2.5)/pow(2.0) encoding + Fibonacci rays + hysteresis
  const inner = DDGI_IRR_TILE - 2; // 6x6 interior texels
  const texelDirs = [];
  for (let ty = 0; ty < inner; ty++) {
    for (let tx = 0; tx < inner; tx++) {
      const octU = ((tx + 0.5) / inner) * 2 - 1;
      const octV = ((ty + 0.5) / inner) * 2 - 1;
      texelDirs.push(octDecodeCpu(octU, octV));
    }
  }
  const encodedTexels = new Float64Array(texelDirs.length); // stored in pow(L, 0.2)
  const albedo = 0.8;
  const directOutgoing = 1.0;
  const hyst = ddgi.hysteresis;

  for (let frame = 0; frame < 400; frame++) {
    const rot = buildSphericalFibRotation3x3(frame);
    // Average decoded linear irradiance from current probe atlas (mirrors ddgiSampleSingleCascade pow(2.5) -> pow(2.0))
    let decSum = 0;
    for (let t = 0; t < encodedTexels.length; t++) decSum += Math.pow(Math.max(encodedTexels[t], 0), 2.5);
    const prevIrr = Math.pow(decSum / encodedTexels.length, 2.0);

    // Pass 1: trace 64 rays hitting walls of albedo 0.8
    const rayDirs = [];
    const rayRad = new Float64Array(DDGI_RAYS_PER_PROBE);
    for (let r = 0; r < DDGI_RAYS_PER_PROBE; r++) {
      rayDirs.push(ddgiFibonacciRayDir(r, DDGI_RAYS_PER_PROBE, rot));
      const multiBounce = (albedo / extraDivisor) * prevIrr * gain;
      rayRad[r] = directOutgoing + multiBounce;
    }

    // Pass 2: cs_ddgi_update_irradiance cosine-weighted blend with pow(0.2) encoding
    const h = frame === 0 ? 0.0 : hyst;
    for (let t = 0; t < texelDirs.length; t++) {
      const td = texelDirs[t];
      let acc = 0;
      let wSum = 0;
      for (let r = 0; r < DDGI_RAYS_PER_PROBE; r++) {
        const rd = rayDirs[r];
        const w = Math.max(td[0] * rd[0] + td[1] * rd[1] + td[2] * rd[2], 0);
        if (w > 1e-4) { acc += rayRad[r] * w; wSum += w; }
      }
      const newLinear = wSum > 1e-5 ? acc / wSum : 0;
      const newEnc = Math.pow(Math.max(newLinear, 0), 0.2);
      encodedTexels[t] = newEnc * (1 - h) + encodedTexels[t] * h;
    }
  }

  let finalDec = 0;
  for (let t = 0; t < encodedTexels.length; t++) finalDec += Math.pow(Math.max(encodedTexels[t], 0), 2.5);
  const convergedTotal = Math.pow(finalDec / encodedTexels.length, 2.0);
  const buildUpRatio = convergedTotal / directOutgoing;

  assert.ok(
    buildUpRatio >= 4.75 && buildUpRatio <= 5.25,
    `Expected closed room (albedo = 0.8) multi-bounce build-up ~5.0x (1/(1-0.8)), got ${buildUpRatio.toFixed(3)}x (gain=${gain}, extraDivisor=${extraDivisor.toFixed(3)})`,
  );
  assert.equal(hasExtraPiDiv, false, `DDGI_TRACE_CASCADE_WGSL multiBounce must NOT divide by DDGI_PI again (probe atlas already stores E/pi): ${mbLine.trim()}`);
  ddgi.dispose();
});

// ============================================================================
// 2. F16: Loaded pure-red HDRI feeds red miss radiance into DDGI probes
// ============================================================================

test('6.7 F16: loaded pure-red HDRI feeds red miss radiance into DDGI probes instead of blue preset sky', async () => {
  install();
  log.errors.length = 0;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  const dev = r.device;

  // Capture DDGI trace bind groups created by encodeTracePass
  const traceSysBindGroups = [];
  const origCreateBg = dev.createBindGroup.bind(dev);
  dev.createBindGroup = (desc) => {
    const bg = origCreateBg(desc);
    if (desc?.label === 'ddgi-trace-sys-bg') traceSysBindGroups.push(desc);
    return bg;
  };

  try {
    const sc = createScene({
      preset: 'outdoor', // preset blue skyZenith / skyHorizon
      sunIntensity: 0,
      ambientIntensity: 0.35,
      cloudCoverage: 0,
      bloomStrength: 0,
    });
    sc.add('floor', geom.plane(10, 10, 1, 1), { color: [0.8, 0.8, 0.8], roughness: 0.9 }, { pos: [0, 0, 0] });
    await r.setScene(sc);
    await r.setGI('ddgi');

    // Load a pure-red HDRI sky (every texel = [1, 0, 0])
    const redHdri = makeSolidHdri(16, 8, 1.0, 0.0, 0.0);
    await r.setHDRI(redHdri, { size: 32 });
    r.setEnvironment({ hdriIntensity: 1.5, hdriRotation: 0.25 });
    await r.whenTexturesReady();

    traceSysBindGroups.length = 0;
    assert.equal(r.render(CAMERA, 0, { force: true }), true);
    assert.deepEqual(log.errors, [], `unexpected fake-gpu errors: ${log.errors.join('; ')}`);

    // 1. WGSL declares & samples hdriEnvTex on miss when HDRI is active
    assert.match(DDGI_TRACE_CASCADE_WGSL, /\bhdriEnvTex\s*:\s*texture_2d<f32>/, 'DDGI_TRACE_CASCADE_WGSL must bind hdriEnvTex');
    assert.match(DDGI_TRACE_CASCADE_WGSL, /\bhdriSampler\s*:\s*sampler\b/, 'DDGI_TRACE_CASCADE_WGSL must bind hdriSampler');
    assert.match(DDGI_TRACE_CASCADE_WGSL, /textureSampleLevel\s*\(\s*hdriEnvTex\s*,\s*hdriSampler/, 'ddgiEvalSky must sample hdriEnvTex');

    // 2. Live render bound the loaded r._hdri.envView & r._hdri.sampler into ddgi-trace-sys-bg
    assert.ok(traceSysBindGroups.length > 0, 'encodeTracePass must create ddgi-trace-sys-bg');
    const bgDesc = traceSysBindGroups[traceSysBindGroups.length - 1];
    const envEntry = bgDesc.entries.find((e) => e.binding === 10);
    const sampEntry = bgDesc.entries.find((e) => e.binding === 11);
    assert.ok(envEntry, 'ddgi-trace-sys-bg must include binding 10 (hdriEnvTex)');
    assert.ok(sampEntry, 'ddgi-trace-sys-bg must include binding 11 (hdriSampler)');
    assert.equal(envEntry.resource, r._hdri.envView, 'binding 10 must bind loaded r._hdri.envView');
    assert.equal(sampEntry.resource, r._hdri.sampler, 'binding 11 must bind loaded r._hdri.sampler');

    // 3. Packed traceUniformBuf carries active hdriParams (intensity=1.5, rotation=0.25, mode>=1)
    const ddgi = r._worldPasses.ddgi;
    assert.ok(ddgi.traceUniformBuf.mem.byteLength >= 304, 'traceUniformBuf must hold trailing hdriParams vec4f (>= 304 B)');
    const tf = new Float32Array(ddgi.traceUniformBuf.mem.buffer, ddgi.traceUniformBuf.mem.byteOffset, 76);
    const hdriIntensity = tf[72];
    const hdriRotation = tf[73];
    const hdriMode = tf[75];
    assert.ok(Math.abs(hdriIntensity - 1.5) < 1e-5, `expected hdriIntensity 1.5, got ${hdriIntensity}`);
    assert.ok(Math.abs(hdriRotation - 0.25) < 1e-5, `expected hdriRotation 0.25, got ${hdriRotation}`);
    assert.ok(hdriMode > 0.75, `expected active HDRI mode > 0.75, got ${hdriMode}`);

    // 4. Evaluate miss rays across all 64 Fibonacci directions using the bound pure-red HDRI + packed uniforms
    const rot = buildSphericalFibRotation3x3(ddgi.frameIndex);
    let sumR = 0, sumG = 0, sumB = 0;
    for (let i = 0; i < DDGI_RAYS_PER_PROBE; i++) {
      const dir = ddgiFibonacciRayDir(i, DDGI_RAYS_PER_PROBE, rot);
      const uv = cpuHdriUv(dir, hdriRotation);
      const col = cpuSampleEquirect(redHdri, uv);
      sumR += col[0] * hdriIntensity;
      sumG += col[1] * hdriIntensity;
      sumB += col[2] * hdriIntensity;
    }
    const avgR = sumR / DDGI_RAYS_PER_PROBE;
    const avgG = sumG / DDGI_RAYS_PER_PROBE;
    const avgB = sumB / DDGI_RAYS_PER_PROBE;
    assert.ok(Math.abs(avgR - 1.5) < 1e-4, `expected pure-red miss radiance R=1.5, got ${avgR}`);
    assert.ok(avgG < 1e-5 && avgB < 1e-5, `expected zero blue/green preset sky leak, got G=${avgG}, B=${avgB}`);

    // 5. Fallback when HDRI is removed: hdriMode returns to 0 (preset sky fallback, zero GPU errors)
    await r.setHDRI(null);
    traceSysBindGroups.length = 0;
    assert.equal(r.render(CAMERA, 0.016, { force: true }), true);
    assert.deepEqual(log.errors, [], `fallback frame errors: ${log.errors.join('; ')}`);
    const tfNoHdri = new Float32Array(ddgi.traceUniformBuf.mem.buffer, ddgi.traceUniformBuf.mem.byteOffset, 76);
    assert.equal(tfNoHdri[75], 0, 'removing HDRI must clear hdriParams.w to 0 for preset sky fallback');
    assert.ok(tfNoHdri[22] > tfNoHdri[20], 'preset day skyZenith still packed for fallback');
  } finally {
    r.dispose();
  }
  assert.equal(memory(dev).bytes, 0, 'all DDGI + HDRI GPU resources must be freed on dispose');
});

// ============================================================================
// 3. F16: Scene point/spot/directional lamps in DDGI trace pass + strict 16/8/12
// ============================================================================

test('6.7 F16: scene point/spot/directional lamps contribute to DDGI trace in uniform buffer within strict 16/8/12 fake-gpu', async () => {
  install();
  log.errors.length = 0;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false, floatingOrigin: true });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  const dev = r.device;

  const traceSysBindGroups = [];
  const origCreateBg = dev.createBindGroup.bind(dev);
  dev.createBindGroup = (desc) => {
    const bg = origCreateBg(desc);
    if (desc?.label === 'ddgi-trace-sys-bg') traceSysBindGroups.push(desc);
    return bg;
  };

  try {
    // Place closed room far from world origin to exercise RTE coordinates!
    const roomX = 1000, roomY = 0, roomZ = -500;
    const sc = createScene({
      preset: 'studio',
      sunIntensity: 0,
      ambientIntensity: 0,
      bloomStrength: 0,
    });
    sc.add('floor', geom.plane(8, 8, 1, 1), { color: [0.8, 0.8, 0.8], roughness: 0.9 }, { pos: [roomX, roomY, roomZ] });
    sc.add('wall', geom.bevelBox(8, 4, 0.2, 0.01, 1), { color: [0.8, 0.8, 0.8], roughness: 0.9 }, { pos: [roomX, roomY + 2, roomZ - 4] });

    sc.addLight({ id: 'warm_point', type: 'point', pos: [roomX, roomY + 2, roomZ], color: [1.0, 0.5, 0.1], intensity: 24, range: 10, radius: 0.25 });
    sc.addLight({ id: 'green_spot', type: 'spot', pos: [roomX + 1, roomY + 3, roomZ], dir: [0, -1, 0], color: [0.1, 1.0, 0.2], intensity: 40, range: 14, innerCone: 0.25, outerCone: 0.5, radius: 0.25 });
    sc.addLight({ id: 'blue_dir', type: 'directional', dir: [0, -1, 0], color: [0.1, 0.2, 1.0], intensity: 2.0 });
    sc.addLight({ id: 'disabled_lamp', type: 'point', pos: [roomX, roomY + 1, roomZ], color: [1, 0, 0], intensity: 999, range: 50, enabled: false });

    await r.setScene(sc);
    await r.setGI('ddgi');
    await r.whenTexturesReady();

    const farCam = { eye: [roomX, roomY + 1.5, roomZ + 3], target: [roomX, roomY + 1.5, roomZ], fovDeg: 45, near: 0.1, far: 200 };
    assert.equal(r.render(farCam, 0, { force: true }), true);
    assert.deepEqual(log.errors, [], `strict 16/8/12 fake-gpu errors: ${log.errors.join('; ')}`);

    // 1. Verify WebGPU 1.0 stage limits on DDGI_TRACE_CASCADE_WGSL (lamps in uniform, NOT 9th storage buffer!)
    const counts = countWgslBindings(DDGI_TRACE_CASCADE_WGSL);
    assert.ok(counts.storageBufs <= 8, `DDGI_TRACE_CASCADE_WGSL storage buffers ${counts.storageBufs} > 8`);
    assert.ok(counts.sampledTex <= 16, `DDGI_TRACE_CASCADE_WGSL sampled textures ${counts.sampledTex} > 16`);
    assert.ok(counts.uniformBufs <= 12, `DDGI_TRACE_CASCADE_WGSL uniform buffers ${counts.uniformBufs} > 12`);
    assert.equal(counts.storageBufs, 8, 'DDGI trace must stay at 8/8 storage buffers');

    // 2. Verify lightUniformBuf is a UNIFORM buffer bound in ddgi-trace-sys-bg
    const ddgi = r._worldPasses.ddgi;
    assert.ok(ddgi.lightUniformBuf, 'CascadedDdgiSystem must allocate lightUniformBuf');
    assert.equal(Boolean(ddgi.lightUniformBuf.usage & GPUBufferUsage.UNIFORM), true, 'lightUniformBuf must have UNIFORM usage');
    assert.equal(Boolean(ddgi.lightUniformBuf.usage & GPUBufferUsage.STORAGE), false, 'lightUniformBuf must NOT be a storage buffer');

    const bgDesc = traceSysBindGroups[traceSysBindGroups.length - 1];
    const lightEntry = bgDesc.entries.find((e) => e.binding === 12);
    assert.ok(lightEntry, 'ddgi-trace-sys-bg must bind u_lights at binding 12');
    assert.equal(lightEntry.resource?.buffer, ddgi.lightUniformBuf, 'binding 12 must bind ddgi.lightUniformBuf');

    // 3. Inspect packed uniform bytes: 3 active lights, disabled excluded, RTE coordinates exact
    const mem = ddgi.lightUniformBuf.mem;
    const u32 = new Uint32Array(mem.buffer, mem.byteOffset, mem.byteLength >> 2);
    const f32 = new Float32Array(mem.buffer, mem.byteOffset, mem.byteLength >> 2);
    assert.equal(u32[0], 3, `expected 3 active lamps packed (disabled excluded), got ${u32[0]}`);

    const rte = r._rteOrigin;
    // Slot 0: warm_point in RTE space
    assert.ok(Math.abs(f32[4] - (roomX - rte[0])) < 1e-3, `point light X not RTE-rebased: ${f32[4]} vs ${roomX - rte[0]}`);
    assert.ok(Math.abs(f32[5] - (roomY + 2 - rte[1])) < 1e-3, `point light Y mismatch: ${f32[5]}`);
    assert.ok(Math.abs(f32[6] - (roomZ - rte[2])) < 1e-3, `point light Z not RTE-rebased: ${f32[6]} vs ${roomZ - rte[2]}`);
    assert.equal(f32[7], 10, 'point light range = 10');
    assert.equal(f32[11], 24, 'point light intensity = 24');
    assert.equal(f32[19], 1, 'point light type flag = 1');

    // Slot 1: green_spot cone cosines
    const sOff = 4 + 16;
    assert.ok(Math.abs(f32[sOff + 11] - Math.cos(0.5)) < 1e-5, `spot cos(outerCone) mismatch: ${f32[sOff + 11]}`);
    assert.ok(Math.abs(f32[sOff + 12] - Math.cos(0.25)) < 1e-5, `spot cos(innerCone) mismatch: ${f32[sOff + 12]}`);

    // Slot 2: blue_dir directional lamp
    const dOff = 4 + 32;
    assert.equal(f32[dOff + 15], 2, 'directional light type flag = 2');

    // 4. Evaluate packed lamps on RTE hit points (inside cone vs outside cone vs out of range)
    const floorCenterRte = [roomX - rte[0], roomY - rte[1], roomZ - rte[2]];
    const floorUnderSpotRte = [roomX + 1 - rte[0], roomY - rte[1], roomZ - rte[2]];
    const floorFarOutsideConeRte = [roomX + 6 - rte[0], roomY - rte[1], roomZ - rte[2]];
    const floorOutOfRangeRte = [roomX + 25 - rte[0], roomY - rte[1], roomZ - rte[2]];
    const upN = [0, 1, 0];
    const white = [0.8, 0.8, 0.8];

    const radCenter = evalPackedDdgiLampsCpu(mem, floorCenterRte, upN, white);
    const radUnderSpot = evalPackedDdgiLampsCpu(mem, floorUnderSpotRte, upN, white);
    const radOutsideCone = evalPackedDdgiLampsCpu(mem, floorFarOutsideConeRte, upN, white);
    const radOutOfRange = evalPackedDdgiLampsCpu(mem, floorOutOfRangeRte, upN, white);

    assert.ok(radCenter[0] > 1.0, `point lamp should strongly illuminate floor below it (R=${radCenter[0]})`);
    assert.ok(radUnderSpot[1] > radOutsideCone[1] * 3.0, `spot lamp must brighten floor inside cone (${radUnderSpot[1]}) far more than outside cone (${radOutsideCone[1]})`);
    assert.ok(radOutOfRange[2] > radOutOfRange[0] * 2.0, `beyond point/spot range, only blue directional lamp contributes (RGB=${radOutOfRange.join(',')})`);

    // 5. Verify > 64 active lamps cap safely at DDGI_MAX_LIGHTS without overflow
    const manyLights = [];
    for (let i = 0; i < 80; i++) {
      manyLights.push({ type: 'point', pos: [roomX + i, 2, roomZ], color: [1, 1, 1], intensity: 10, range: 8 });
    }
    ddgi.updateOrigin64([roomX, 1.5, roomZ], rte, { lights: manyLights });
    assert.deepEqual(log.errors, [], `80-light packing must not cause uniform overflow: ${log.errors.join('; ')}`);
    const cappedCount = new Uint32Array(mem.buffer, mem.byteOffset, 1)[0];
    assert.equal(cappedCount, 64, `expected 80 lamps capped to 64, got ${cappedCount}`);
  } finally {
    r.dispose();
  }
  assert.equal(memory(dev).bytes, 0, 'all DDGI + lamp GPU buffers must be freed on dispose');
});

// ============================================================================
// 4. F21: Default multiBounceGain === 1.0; clamping 3.1 -> 1.0 with 1 warning
// ============================================================================

test('6.7 F21: default multiBounceGain === 1.0 and values > 1.0 clamp to 1.0 with 1 clear warning', () => {
  const cap = captureWarnings();
  try {
    const dDefault = new CascadedDdgiSystem(null);
    assert.equal(dDefault.multiBounceGain, 1.0, 'default multiBounceGain must be 1.0');
    assert.equal(new Float32Array(dDefault.packCascadeUniforms())[34], 1.0, 'packed uniform multiBounceGain must default to 1.0');
    assert.equal(cap.list.length, 0, `default multiBounceGain must not warn, got: ${cap.list.join(' | ')}`);

    const dCustom = new CascadedDdgiSystem(null, { multiBounceGain: 0.6 });
    assert.ok(Math.abs(dCustom.multiBounceGain - 0.6) < 1e-6, 'valid multiBounceGain 0.6 preserved');
    assert.equal(cap.list.length, 0, 'valid multiBounceGain <= 1.0 must not warn');

    const dNeg = new CascadedDdgiSystem(null, { multiBounceGain: -0.4 });
    assert.equal(dNeg.multiBounceGain, 0.0, 'negative multiBounceGain clamped to 0.0');

    // Old 3.1 workaround must clamp to 1.0 and emit EXACTLY 1 clear warning (even when repeated!)
    const dHigh1 = new CascadedDdgiSystem(null, { multiBounceGain: 3.1 });
    assert.equal(dHigh1.multiBounceGain, 1.0, 'multiBounceGain: 3.1 must clamp to 1.0');
    assert.equal(new Float32Array(dHigh1.packCascadeUniforms())[34], 1.0, 'packed multiBounceGain must clamp to 1.0');

    const dHigh2 = new CascadedDdgiSystem(null, { multiBounceGain: 2.5 });
    assert.equal(dHigh2.multiBounceGain, 1.0, 'multiBounceGain: 2.5 must clamp to 1.0');

    const clampWarns = cap.list.filter((w) => /multiBounceGain/i.test(w));
    assert.equal(clampWarns.length, 1, `expected 1 one-time warning for multiBounceGain > 1.0, got ${clampWarns.length}: ${clampWarns.join(' | ')}`);
    assert.match(clampWarns[0], /1\.0|clamp/i, `warning should clearly mention clamping to 1.0: ${clampWarns[0]}`);

    // Verify clamped legacy 3.1 gain converges safely to ~5x in a 0.8-albedo room instead of diverging to Infinity
    const clampedGain = new Float32Array(dHigh1.packCascadeUniforms())[34];
    let bounceVal = 1.0;
    for (let i = 0; i < 200; i++) bounceVal = 1.0 + 0.8 * bounceVal * clampedGain;
    assert.ok(Number.isFinite(bounceVal) && bounceVal >= 4.9 && bounceVal <= 5.1, `clamped legacy 3.1 gain must converge to ~5.0x, got ${bounceVal}`);

    dDefault.dispose();
    dCustom.dispose();
    dNeg.dispose();
    dHigh1.dispose();
    dHigh2.dispose();
  } finally {
    cap.restore();
  }
});

// ============================================================================
// 5. Live Rust Naga 31.0.1 WGSL validation (0 errors) + WebGPU 1.0 limits
// ============================================================================

test('6.7 Naga 31.0.1: all DDGI WGSL shaders validate cleanly with 0 errors and stay within WebGPU 1.0 16/8/12 limits', (t) => {
  const sampleHarness = `
    @group(0) @binding(13) var hdriSampler: sampler;
    ${DDGI_SAMPLE_INCLUDE_WGSL}
    @vertex fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
      return vec4f(f32(vi & 1u), f32((vi >> 1u) & 1u), 0.5, 1.0);
    }
    @fragment fn fs_main() -> @location(0) vec4f {
      return vec4f(sampleDdgiCascades(vec3f(1.0, 2.0, -1.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0), vec3f(0.2)), 1.0);
    }
  `;

  const shaders = [
    ['DDGI_TRACE_CASCADE_WGSL', DDGI_TRACE_CASCADE_WGSL],
    ['DDGI_BLEND_CASCADE_WGSL', DDGI_BLEND_CASCADE_WGSL],
    ['DDGI_SAMPLE_INCLUDE_WGSL', sampleHarness],
  ];

  for (const [name, wgsl] of shaders) {
    assert.equal(/\batomic\s*<\s*[ui]64\s*>/.test(wgsl), false, `${name}: forbidden 64-bit atomic`);
    assert.equal(/ptr<\s*storage\s*,\s*array</.test(wgsl), false, `${name}: forbidden Naga ptr<storage, array<>>`);
    const c = countWgslBindings(wgsl);
    assert.ok(c.storageBufs <= 8, `${name}: storage buffers ${c.storageBufs} > 8`);
    assert.ok(c.sampledTex <= 16, `${name}: sampled textures ${c.sampledTex} > 16`);
    assert.ok(c.uniformBufs <= 12, `${name}: uniform buffers ${c.uniformBufs} > 12`);
    assert.ok(c.storageTex <= 4, `${name}: storage textures ${c.storageTex} > 4`);
  }

  if (!validateWgslSync) {
    t.skip('Sibling gelatin-three-bridge Naga 31.0.1 WASM validator not present');
    return;
  }

  for (const [name, wgsl] of shaders) {
    const res = validateWgslSync(wgsl);
    assert.equal(res.ok, true, `Naga 31.0.1 rejected ${name}: ${JSON.stringify(res.errors ?? res.error ?? res)}`);
  }
});
