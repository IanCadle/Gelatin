import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { install, canvas, log, devices } from './helpers/fake-gpu.mjs';
import { createScene, geom, mat4, vec3 } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import { packLights } from '../src/gpu/light-pack.mjs';
import { buildLeanDirectPbrWgsl, traitBits } from '../src/gpu/pbr-include.mjs';
import { PBR_MESH_WGSL, SHADOW_OPAQUE_WGSL, SHADOW_WGSL } from '../src/gpu/shaders-core.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const VOGEL4 = [[0.3536, 0], [-0.4515, 0.4137], [0.0691, -0.7875], [0.5691, 0.7423]];
const ROT4 = [[1, 0], [0.3827, 0.9239], [-0.7071, 0.7071], [-0.9239, -0.3827]];
const VOGEL8 = [
  [0.25, 0], [-0.3193, 0.2925], [0.0489, -0.5569], [0.4024, 0.5249],
  [-0.7385, -0.1308], [0.6996, -0.445], [-0.2341, 0.8705], [-0.446, -0.8594],
];

const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const quant16 = (z) => Math.round(clamp(z, 0, 1) * 65535) / 65535;

function project(M, p) {
  const x = M[0] * p[0] + M[4] * p[1] + M[8] * p[2] + M[12];
  const y = M[1] * p[0] + M[5] * p[1] + M[9] * p[2] + M[13];
  const z = M[2] * p[0] + M[6] * p[1] + M[10] * p[2] + M[14];
  const w = M[3] * p[0] + M[7] * p[1] + M[11] * p[2] + M[15];
  return [x / w, y / w, z / w];
}

// Exact depth16unorm hardware rasterization of horizontal plane y = yPlane with WebGPU depthBias & depthBiasSlopeScale.
function storedPlaneZ(invM, yPlane, u, v, size, ds) {
  const cx = 2 * u - 1, cy = 1 - 2 * v;
  const y0 = invM[1] * cx + invM[5] * cy + invM[13];
  const dyDz = invM[9];
  const zTrue = (yPlane - y0) / dyDz;
  const dzDcx = -invM[1] / dyDz;
  const dzDcy = -invM[5] / dyDz;
  const maxSlopePx = Math.max(Math.abs(dzDcx * 2 / size), Math.abs(dzDcy * 2 / size));
  const hwBias = (ds.depthBias ?? 0) / 65535 + (ds.depthBiasSlopeScale ?? 0) * maxSlopePx;
  return quant16(zTrue + hwBias);
}

function sampleCmpPlane(invM, yPlane, tu, tv, refZ, size, ds) {
  const fx = tu * size - 0.5, fy = tv * size - 0.5;
  const ix = Math.floor(fx), iy = Math.floor(fy);
  const wx = fx - ix, wy = fy - iy;
  let cmp = 0;
  for (let dy = 0; dy <= 1; dy++) {
    for (let dx = 0; dx <= 1; dx++) {
      const zMap = storedPlaneZ(invM, yPlane, (ix + dx + 0.5) / size, (iy + dy + 0.5) / size, size, ds);
      if (refZ <= zMap) cmp += (dx ? wx : 1 - wx) * (dy ? wy : 1 - wy);
    }
  }
  return cmp;
}

// Mirrors PBR_HDR sPcf (c0 PCSS + sPcf4 fallback, c1 sPcf4), lean direct VOGEL4, and terrain 4-tap PCF.
function minFlatGroundVis(M, sun, size, nb, db, ds, mode) {
  const invM = mat4.invert(M, new Float32Array(16));
  const nl = clamp(sun[1], 0, 1);
  let minVis = 1;
  for (let gx = 0; gx < 5; gx++) {
    for (let gz = 0; gz < 5; gz++) {
      const wp = [gx * 0.0041, 0, gz * 0.0041];
      const h = nb * (1 + 1.5 * (1 - nl));
      const sp = project(M, [wp[0], wp[1] + h, wp[2]]);
      const su = [sp[0] * 0.5 + 0.5, 0.5 - sp[1] * 0.5];
      const rd = clamp(sp[2] - db * (1 + 1.2 * (1 - nl)), 0, 1);
      if (mode === 'lean0' || mode === 'lean1') {
        const fr = (mode === 'lean0' ? 2.1 : 2.3) / size;
        for (const rt of ROT4) {
          let vs = 0;
          for (const o of VOGEL4) {
            vs += sampleCmpPlane(invM, 0, su[0] + (o[0] * rt[0] - o[1] * rt[1]) * fr, su[1] + (o[0] * rt[1] + o[1] * rt[0]) * fr, rd, size, ds);
          }
          minVis = Math.min(minVis, vs * 0.25);
        }
      } else if (mode === 'full1') {
        const fr = 2.6 / size;
        for (let a = 0; a < 8; a++) {
          const ra = a * Math.PI * 0.25, c = Math.cos(ra), s = Math.sin(ra);
          let vs = 0;
          for (let i = 0; i < 4; i++) {
            const o = VOGEL8[i * 2];
            vs += sampleCmpPlane(invM, 0, su[0] + (o[0] * c - o[1] * s) * fr, su[1] + (o[0] * s + o[1] * c) * fr, rd, size, ds);
          }
          minVis = Math.min(minVis, vs * 0.25);
        }
      } else if (mode === 'terrain') {
        const o = 1.6 / size;
        const vs = sampleCmpPlane(invM, 0, su[0] - o, su[1] - o, rd, size, ds)
          + sampleCmpPlane(invM, 0, su[0] + o, su[1] - o, rd, size, ds)
          + sampleCmpPlane(invM, 0, su[0] - o, su[1] + o, rd, size, ds)
          + sampleCmpPlane(invM, 0, su[0] + o, su[1] + o, rd, size, ds);
        minVis = Math.min(minVis, vs * 0.25);
      } else if (mode === 'full0') {
        const sr = 2.4 * 1.5 / size;
        for (let a = 0; a < 8; a++) {
          const ra = a * Math.PI * 0.25, c0 = Math.cos(ra), s0 = Math.sin(ra);
          let blk = 0, bC = 0;
          for (let b = 0; b < 4; b++) {
            const o = VOGEL8[b * 2 + 1];
            const bu = su[0] + (o[0] * c0 - o[1] * s0) * sr, bv = su[1] + (o[0] * s0 + o[1] * c0) * sr;
            const bd = storedPlaneZ(invM, 0, (Math.floor(bu * size) + 0.5) / size, (Math.floor(bv * size) + 0.5) / size, size, ds);
            if (bd < rd) { blk += bd; bC += 1; }
          }
          if (bC < 0.5 || bC > 3.5) {
            const fr = 2.4 / size;
            let vs = 0;
            for (let i = 0; i < 4; i++) {
              const o = VOGEL8[i * 2];
              vs += sampleCmpPlane(invM, 0, su[0] + (o[0] * c0 - o[1] * s0) * fr, su[1] + (o[0] * s0 + o[1] * c0) * fr, rd, size, ds);
            }
            minVis = Math.min(minVis, vs * 0.25);
          } else {
            const dsx = [M[0], M[1], M[2]], dsy = [M[8], M[9], M[10]];
            const det = dsx[0] * dsy[1] - dsx[1] * dsy[0];
            const rpBx = Math.abs(det) > 1e-9 ? clamp((dsy[1] * dsx[2] - dsx[1] * dsy[2]) / det, -8, 8) : 0;
            const rpBy = Math.abs(det) > 1e-9 ? clamp((dsx[0] * dsy[2] - dsy[0] * dsx[2]) / det, -8, 8) : 0;
            const blocker = blk / bC;
            const fr = Math.max(1 / size, 2.4 * clamp(((rd - blocker) / Math.max(blocker, 0.02)) * 18, 0.65, 2.2) / size);
            let vs = 0;
            for (let i = 0; i < 8; i++) {
              const o = VOGEL8[i];
              const dx = (o[0] * c0 - o[1] * s0) * fr, dy = (o[0] * s0 + o[1] * c0) * fr;
              const rOff = clamp(dx * 2 * rpBx + dy * (-2) * rpBy, -0.004, 0.004);
              vs += sampleCmpPlane(invM, 0, su[0] + dx, su[1] + dy, clamp(rd + rOff, 0, 1), size, ds);
            }
            minVis = Math.min(minVis, vs * 0.125);
          }
        }
      }
    }
  }
  return minVis;
}

function make80mKerbScene(envOpts = {}) {
  const scene = createScene({ preset: 'outdoor', sunElevation: 45, sunAzimuth: 35, shadowStrength: 1, ...envOpts });
  scene.add('ground', geom.plane(80, 80, 1, 1), { color: '#999999', roughness: 0.85 }, { pos: [0, 0, 0], castShadow: true });
  scene.add('kerb', geom.bevelBox(0.25, 0.05, 2.0, 0.005, 1), { color: '#777777', roughness: 0.8 }, { pos: [0, 0.025, 0], castShadow: true });
  // Boundary structures defining an 80 m outdoor scene envelope
  scene.add('postA', geom.bevelBox(1, 10, 1, 0.05, 1), { color: '#888888' }, { pos: [-39.5, 5, -39.5], castShadow: true });
  scene.add('postB', geom.bevelBox(1, 10, 1, 0.05, 1), { color: '#888888' }, { pos: [39.5, 5, 39.5], castShadow: true });
  return scene;
}

test('6.1 (F15): 5 cm kerb near the camera casts a sun shadow in an 80 m scene, and biases scale with texel size and depth range', async () => {
  install();
  const cam = { pos: [0, 1.7, 4], target: [0, 0.05, 0], up: [0, 1, 0] };
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false, shadows: true });
  try {
    await r.init(canvas(320, 180));
    await r.setScene(make80mKerbScene());
    await r.whenReady();
    r.render(cam, 0.1, { force: true });

    const dsSh = r._pipes.described.shO().depthStencil;
    assert.equal(dsSh.format, 'depth16unorm', 'sun shadow pipeline must keep depth16unorm');
    assert.equal(dsSh.depthBias, 2);
    assert.equal(dsSh.depthBiasSlopeScale, 1.5);

    const f = new Float32Array(r._frameBuffer.mem.buffer);
    const size = f[124], nb0 = f[125], db0 = f[126], nb1 = f[289], db1 = f[290];
    assert.equal(size, 1536, 'default shadowSize is 1536');

    // Exact shadow-map comparison for a 5 cm kerb top (y = 0.05) shadowing flat ground (y = 0) at 45 deg sun
    const sun = r._settings.environment.sunDir;
    const nl = clamp(sun[1], 0, 1);
    const M0 = r._sunMatrices[0];
    const invM0 = mat4.invert(M0, new Float32Array(16));
    const h = nb0 * (1 + 1.5 * (1 - nl));
    const sp = project(M0, [0, h, 0]);
    const su = [sp[0] * 0.5 + 0.5, 0.5 - sp[1] * 0.5];
    const rd = clamp(sp[2] - db0 * (1 + 1.2 * (1 - nl)), 0, 1);
    const zKerb = storedPlaneZ(invM0, 0.05, su[0], su[1], size, dsSh);
    assert.ok(zKerb < rd, `5 cm kerb in 80 m scene must cast shadow (zKerb=${zKerb.toFixed(6)} must be < rd=${rd.toFixed(6)})`);

    assert.ok(db0 > 0 && db0 < 0.0001, `80 m scene cascade 0 depth bias should scale down with depth range, got ${db0}`);
    assert.ok(db1 > 0 && db1 < 0.0002, `80 m scene cascade 1 depth bias should scale down with depth range, got ${db1}`);

    // Higher shadow map resolution shrinks texel-scaled normal bias proportionally
    const r2k = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false, shadows: true, shadowSize: 2048 });
    try {
      await r2k.init(canvas(320, 180));
      await r2k.setScene(make80mKerbScene());
      await r2k.whenReady();
      r2k.render(cam, 0.1, { force: true });
      const f2k = new Float32Array(r2k._frameBuffer.mem.buffer);
      assert.ok(f2k[125] < nb0 * 0.8, `2048 shadow map must shrink cascade 0 normalBias vs 1536 (${f2k[125]} vs ${nb0})`);
      assert.ok(f2k[289] < nb1 * 0.8, `2048 shadow map must shrink cascade 1 normalBias vs 1536 (${f2k[289]} vs ${nb1})`);
      assert.ok(f2k[126] < db0, `2048 shadow map must shrink cascade 0 depthBias vs 1536 (${f2k[126]} vs ${db0})`);
    } finally { r2k.dispose(); }

    // Cached shadow frames (shadowAutoUpdate: false) keep identical scaled biases
    r.setEnvironment({ shadowAutoUpdate: false });
    r.render(cam, 0.2, { force: true });
    const fCached1 = Float32Array.from(new Float32Array(r._frameBuffer.mem.buffer));
    r.render(cam, 0.3, { force: true });
    const fCached2 = new Float32Array(r._frameBuffer.mem.buffer);
    assert.equal(fCached2[125], fCached1[125]);
    assert.equal(fCached2[126], fCached1[126]);
    assert.equal(fCached2[289], fCached1[289]);
    assert.equal(fCached2[290], fCached1[290]);
  } finally {
    r.dispose();
  }
});

test('6.1: flat ground has zero shadow acne/speckle across elevations, azimuths, cascades, and shader paths', async () => {
  install();
  const cam = { pos: [0, 1.7, 4], target: [0, 0.05, 0], up: [0, 1, 0] };
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false, shadows: true });
  try {
    await r.init(canvas(320, 180));
    await r.setScene(make80mKerbScene());
    await r.whenReady();
    const dsSh = r._pipes.described.shO().depthStencil;
    let t = 0;
    for (const elev of [15, 30, 45, 70, 89]) {
      for (const az of [0, 22.5, 45]) {
        r.setEnvironment({ sunElevation: elev, sunAzimuth: az });
        r.render(cam, t += 0.1, { force: true });
        const f = new Float32Array(r._frameBuffer.mem.buffer);
        const size = f[124], nb0 = f[125], db0 = f[126], nb1 = f[289], db1 = f[290];
        const sun = r._settings.environment.sunDir;
        for (const mode of ['full0', 'lean0', 'terrain']) {
          const vis = minFlatGroundVis(r._sunMatrices[0], sun, size, nb0, db0, dsSh, mode);
          assert.equal(vis, 1, `flat ground speckle in ${mode} at elev=${elev}, az=${az} (vis=${vis})`);
        }
        for (const mode of ['full1', 'lean1', 'terrain']) {
          const vis = minFlatGroundVis(r._sunMatrices[1], sun, size, nb1, db1, dsSh, mode);
          assert.equal(vis, 1, `flat ground speckle in ${mode} at elev=${elev}, az=${az} (vis=${vis})`);
        }
      }
    }
  } finally {
    r.dispose();
  }
});

test('6.1: author-supplied shadowNormalBias always wins, including explicit 0', async () => {
  install();
  const cam = { pos: [0, 1.7, 4], target: [0, 0.05, 0], up: [0, 1, 0] };
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false, shadows: true });
  try {
    await r.init(canvas(320, 180));
    await r.setScene(make80mKerbScene({ shadowNormalBias: 0.042 }));
    await r.whenReady();
    r.render(cam, 0.1, { force: true });
    let f = new Float32Array(r._frameBuffer.mem.buffer);
    assert.ok(Math.abs(f[125] - 0.042) < 1e-6, `explicit shadowNormalBias must win on cascade 0 (got ${f[125]})`);
    assert.ok(Math.abs(f[289] - 0.042) < 1e-6, `explicit shadowNormalBias must win on cascade 1 (got ${f[289]})`);

    r.setEnvironment({ shadowNormalBias: 0 });
    r.render(cam, 0.2, { force: true });
    f = new Float32Array(r._frameBuffer.mem.buffer);
    assert.equal(f[125], 0, 'explicit shadowNormalBias: 0 must win on cascade 0');
    assert.equal(f[289], 0, 'explicit shadowNormalBias: 0 must win on cascade 1');

    r.setEnvironment({ shadowNormalBias: null });
    r.render(cam, 0.3, { force: true });
    f = new Float32Array(r._frameBuffer.mem.buffer);
    assert.ok(f[125] > 0 && f[289] > f[125], `null shadowNormalBias restores scaled per-cascade bias (${f[125]}, ${f[289]})`);
  } finally {
    r.dispose();
  }
});

test('6.1: custom shadow pass depthStencil matches built-in shadow pipelines and keeps depth16unorm', async () => {
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false, shadows: true });
  try {
    await r.init(canvas(320, 180));
    await r.setScene(make80mKerbScene());
    await r.whenReady();
    const customWgsl = `struct ShU{vp:mat4x4f};@group(0)@binding(0)var<uniform>u_sh:ShU;@vertex fn vs_shadow(@builtin(vertex_index)vi:u32)->@builtin(position)vec4f{return u_sh.vp*vec4f(f32(vi),0.0,0.0,1.0);}`;
    const dev = devices.at(-1);
    const created = [];
    const origCreate = dev.createRenderPipeline.bind(dev);
    dev.createRenderPipeline = (desc) => { created.push(desc); return origCreate(desc); };
    r.addShadowPass({ id: 'custom-kerb-shadow', wgsl: customWgsl, vertexEntry: 'vs_shadow', draw() {} });

    const builtinDs = r._pipes.described.shO().depthStencil;
    const customDs = created.at(-1)?.depthStencil;
    assert.ok(customDs, 'custom shadow pass must create a pipeline with depthStencil');
    assert.equal(customDs.format, 'depth16unorm', 'custom shadow pass must keep depth16unorm');
    assert.deepEqual(customDs, builtinDs, 'custom shadow pass depthStencil must match built-in shadow pipelines');
  } finally {
    r.dispose();
  }
});

test('6.1: lamp shadows and shared local-shadow pipelines remain unchanged', async () => {
  install();
  const lights = [
    { type: 'spot', pos: [0, 5, 2], dir: [0, -1, -0.3], range: 18, intensity: 40, outerCone: 0.6, castShadow: true },
    { type: 'spot', pos: [3, 4, 0], dir: [-0.4, -1, 0], range: 12, intensity: 25, outerCone: 0.5, castShadow: true, shadowNormalBias: 0.002, shadowBias: 0.00016, shadowNear: 0.03 },
    { type: 'point', pos: [-3, 3, 1], range: 10, intensity: 18, castShadow: true },
  ];
  const out = new Float32Array(lights.length * 16);
  const mats = new Float32Array(12 * 16);
  const masks = new Uint32Array(12);
  const slices = packLights(lights, true, out, mats, [0, 0, 0], masks);
  assert.equal(slices, 8, '2 spots + 1 point = 8 local shadow slices');
  assert.equal(out[14], 1, 'default spot keeps unmodified raw slice code (uses shader 0.004 / 0.0003 defaults)');
  assert.equal(out[16 + 14], (2 | (4 << 4) | (4 << 13) | 4194304), 'custom spot bias packing is unchanged');
  assert.equal(out[32 + 14], -3, 'default point light keeps unmodified negative slice code');

  const scene = make80mKerbScene();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false, shadows: true });
  try {
    await r.init(canvas(320, 180));
    await r.setScene(scene);
    r.setLights(lights);
    r.render({ pos: [0, 2, 6], target: [0, 0.5, 0], up: [0, 1, 0] }, 0.05, { force: true });
    await r.whenReady();
    r.invalidateSunShadow();
    log.calls.length = 0;
    log.errors.length = 0;
    r.render({ pos: [0, 2, 6], target: [0, 0.5, 0], up: [0, 1, 0] }, 0.1, { force: true });
    assert.deepEqual(log.errors, []);
    const localCalls = log.calls.filter((c) => c.pass?.label?.startsWith('local-shadow-'));
    assert.ok(localCalls.length > 0, 'local lamp shadow passes drew casters');
    for (const call of localCalls) {
      assert.deepEqual(call.pipeline.d.depthStencil, {
        format: 'depth16unorm',
        depthWriteEnabled: true,
        depthCompare: 'less-equal',
        depthBias: 2,
        depthBiasSlopeScale: 1.5,
      }, 'local lamp shadow pass pipeline depthStencil must remain unchanged');
    }
  } finally {
    r.dispose();
  }
});

test('6.1: cold lean startup shader stays under 9,000 chars and Rust Naga 31.0.1 validates shadow WGSL', async () => {
  const cold = buildLeanDirectPbrWgsl(traitBits({ SKY: 1, SHADOW: 1 }), false, { simpleMat: true, agxOnly: true });
  assert.ok(cold.length < 9000, `cold startup shader must stay < 9000 chars, got ${cold.length}`);

  const bridgePath = [
    resolve(HERE, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs'),
    resolve(HERE, '../../../gelatin-three-bridge/src/glsl-bridge-loader.mjs'),
  ].find((p) => fs.existsSync(p));
  if (!bridgePath) return;
  const { validateWgsl } = await import(pathToFileURL(bridgePath).href);
  assert.equal(typeof validateWgsl, 'function');
  for (const [label, wgsl] of [
    ['coldLeanPbr', cold],
    ['PBR_MESH_WGSL', PBR_MESH_WGSL],
    ['SHADOW_OPAQUE_WGSL', SHADOW_OPAQUE_WGSL],
    ['SHADOW_WGSL', SHADOW_WGSL],
  ]) {
    const res = await validateWgsl(wgsl);
    assert.equal(res.ok, true, `Naga 31.0.1 rejected ${label}: ${res.error ?? JSON.stringify(res)}`);
  }
});
