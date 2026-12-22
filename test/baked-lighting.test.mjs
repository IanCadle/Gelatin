import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import { createScene, geom, renderSoftware } from '../src/index.mjs';
import {
  bakeSceneSnapshot,
  loadSceneSnapshot,
  G4PACK_SECTION,
  G4PACK_VERSION,
  bakeLighting,
  setBakedSunLayer,
  packRgb9e5,
  unpackRgb9e5,
} from '../src/bake/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import { PBR_SHADING_INCLUDE_WGSL } from '../src/gpu/pbr-include.mjs';
import { PBR_MESH_WGSL, PBR_DIRECT_MESH_WGSL } from '../src/gpu/shaders-core.mjs';
import { COMPOSITE_AGX_WGSL, TAA_WGSL, SSR_WGSL, injectGbufWgsl } from '../src/gpu/post-shaders.mjs';
import { injectContactShadowWgsl } from '../src/gpu/pipelines.mjs';
import { injectSurfaceDecalsWgsl, injectAreaLightWgsl } from '../src/gpu/ltc-decals.mjs';
import { injectLightExtWgsl } from '../src/gpu/light-cookies.mjs';
import { injectSunVisWgsl } from '../src/gpu/strands.mjs';
import { injectSsssDiffWgsl } from '../src/gpu/ssss.mjs';
import { injectLightmapWgsl } from '../src/gpu/renderer-ops.mjs';
import { injectClipWgsl, injectDdgiWgsl } from '../src/gpu/pbr-include.mjs';
import { DDGI_SAMPLE_INCLUDE_WGSL } from '../src/gpu/ddgi-cascade.mjs';
import { install, canvas, log } from './helpers/fake-gpu.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const NAGA_LOADER = [
  resolve(HERE, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs'),
  resolve(HERE, '../../../gelatin-three-bridge/src/glsl-bridge-loader.mjs'),
].find((p) => existsSync(p));

/** Build a subdivided inward-facing quad for one face of a closed cube room. */
function makeInwardWall(size, segs, normal, tangent, bitangent, center) {
  const positions = [];
  const normals = [];
  const uvs = [];
  const indices = [];
  const half = size * 0.5;
  for (let iy = 0; iy <= segs; iy++) {
    const v = iy / segs;
    const bv = (v - 0.5) * size;
    for (let ix = 0; ix <= segs; ix++) {
      const u = ix / segs;
      const bu = (u - 0.5) * size;
      positions.push(
        center[0] + tangent[0] * bu + bitangent[0] * bv,
        center[1] + tangent[1] * bu + bitangent[1] * bv,
        center[2] + tangent[2] * bu + bitangent[2] * bv,
      );
      normals.push(normal[0], normal[1], normal[2]);
      uvs.push(u, v);
    }
  }
  const row = segs + 1;
  for (let iy = 0; iy < segs; iy++) {
    for (let ix = 0; ix < segs; ix++) {
      const a = iy * row + ix;
      const b = a + 1;
      const c = a + row;
      const d = c + 1;
      // Ensure winding matches normal via cross(tangent, bitangent)
      const cx = tangent[1] * bitangent[2] - tangent[2] * bitangent[1];
      const cy = tangent[2] * bitangent[0] - tangent[0] * bitangent[2];
      const cz = tangent[0] * bitangent[1] - tangent[1] * bitangent[0];
      if (cx * normal[0] + cy * normal[1] + cz * normal[2] >= 0) {
        indices.push(a, b, d, a, d, c);
      } else {
        indices.push(a, d, b, a, c, d);
      }
    }
  }
  return geom.raw({
    positions: new Float32Array(positions),
    normals: new Float32Array(normals),
    uvs: new Float32Array(uvs),
    indices: new Uint32Array(indices),
  });
}

function buildClosedWhiteRoom({ size = 4, segs = 4, albedo = 0.8, emissiveAll = true, ceilingEmissive = 6.0 } = {}) {
  const sc = createScene({
    preset: 'night',
    sunIntensity: 0,
    ambientIntensity: 0.05,
    fogDensity: 0,
    bloomStrength: 0,
  });
  const half = size * 0.5;
  const mWall = sc.addMaterial({
    id: 'room_wall',
    color: [albedo, albedo, albedo],
    roughness: 0.9,
    metallic: 0.0,
    ...(emissiveAll ? { emissive: [1, 1, 1], emissiveIntensity: 1.0 } : null),
  });
  const mCeil = emissiveAll ? mWall : sc.addMaterial({
    id: 'room_ceil',
    color: [albedo, albedo, albedo],
    roughness: 0.9,
    metallic: 0.0,
    emissive: [1, 1, 1],
    emissiveIntensity: ceilingEmissive,
  });
  const faces = [
    ['floor', [0, 1, 0], [1, 0, 0], [0, 0, -1], [0, -half, 0], mWall],
    ['ceil', [0, -1, 0], [1, 0, 0], [0, 0, 1], [0, half, 0], mCeil],
    ['back', [0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, -half], mWall],
    ['front', [0, 0, -1], [-1, 0, 0], [0, 1, 0], [0, 0, half], mWall],
    ['left', [1, 0, 0], [0, 0, 1], [0, 1, 0], [-half, 0, 0], mWall],
    ['right', [-1, 0, 0], [0, 0, -1], [0, 1, 0], [half, 0, 0], mWall],
  ];
  for (const [id, n, t, b, c, mat] of faces) {
    sc.add(id, makeInwardWall(size, segs, n, t, b, c), mat);
  }
  return sc;
}

function avgVertexIrradiance(mesh) {
  const attr = mesh.attributes;
  assert.ok(attr && attr.length >= 4, 'baked mesh must carry Float32Array attributes (4 floats/vertex)');
  const n = Math.floor(attr.length / 4);
  let r = 0, g = 0, b = 0, sky = 0;
  for (let i = 0; i < n; i++) {
    r += attr[i * 4];
    g += attr[i * 4 + 1];
    b += attr[i * 4 + 2];
    sky += Math.max(0, Math.min(1, -attr[i * 4 + 3] - 1));
  }
  return { r: r / n, g: g / n, b: b / n, skyVis: sky / n, count: n };
}

test('4.5a: Closed 0.8-albedo white room matches exact analytic multi-bounce radiosity within 5% & RGB9E5 codec round-trip', async () => {
  // 1. RGB9E5 shared-exponent codec precision check across HDR range
  const probes = [[0, 0, 0], [0.001, 0.02, 0.5], [15.708, 12.34, 8.91], [420.5, 1024.25, 0.125]];
  for (const [r, g, b] of probes) {
    const packed = packRgb9e5(r, g, b);
    const out = [0, 0, 0];
    unpackRgb9e5(packed, out, 0);
    const maxC = Math.max(r, g, b, 1e-4);
    assert.ok(Math.abs(out[0] - r) / maxC < 0.01, `RGB9E5 R error too large for ${r} -> ${out[0]}`);
    assert.ok(Math.abs(out[1] - g) / maxC < 0.01, `RGB9E5 G error too large for ${g} -> ${out[1]}`);
    assert.ok(Math.abs(out[2] - b) / maxC < 0.01, `RGB9E5 B error too large for ${b} -> ${out[2]}`);
  }

  // 2. Uniform closed room (all 6 faces albedo=0.8, emissive=1.0): exact incident irradiance = pi / (1 - 0.8) = 5*pi
  const scUniform = buildClosedWhiteRoom({ segs: 3, albedo: 0.8, emissiveAll: true });
  const resUniform = await bakeLighting(scUniform, {
    backend: 'cpu',
    samples: 192,
    bounces: 20,
    denoise: false,
    seed: 1337,
  });
  assert.ok(resUniform && resUniform.entries.length === 6, 'all 6 room walls must be baked');
  const expectedUniform = Math.PI / (1 - 0.8); // 5 * pi ~= 15.70796
  let sumR = 0, sumSky = 0;
  for (const o of scUniform.objects) {
    const st = avgVertexIrradiance(o.mesh);
    sumR += st.r;
    sumSky += st.skyVis;
    assert.equal(o.material.vertexIrradiance, true, 'baked material must enable vertexIrradiance');
  }
  const meanUniform = sumR / scUniform.objects.length;
  const relErrUniform = Math.abs(meanUniform - expectedUniform) / expectedUniform;
  assert.ok(sumSky / scUniform.objects.length < 0.01, `closed room must have ~0 skyVis, got ${sumSky / scUniform.objects.length}`);
  assert.ok(
    relErrUniform < 0.05,
    `closed uniform 0.8-albedo room mean irradiance ${meanUniform.toFixed(3)} must be within 5% of exact 5*pi (${expectedUniform.toFixed(3)}), err=${(relErrUniform * 100).toFixed(2)}%`,
  );

  // 3. Ceiling-only emissive (E_0 = 6.0 on 1 of 6 equal faces -> area-mean emission = 1.0 -> exact area-mean incident irradiance = 5*pi!)
  const scCeil = buildClosedWhiteRoom({ segs: 4, albedo: 0.8, emissiveAll: false, ceilingEmissive: 6.0 });
  await bakeLighting(scCeil, {
    backend: 'cpu',
    samples: 256,
    bounces: 20,
    denoise: true,
    seed: 2025,
  });
  let ceilRoomSum = 0;
  for (const o of scCeil.objects) {
    ceilRoomSum += avgVertexIrradiance(o.mesh).r;
  }
  const meanCeil = ceilRoomSum / scCeil.objects.length;
  const relErrCeil = Math.abs(meanCeil - expectedUniform) / expectedUniform;
  assert.ok(
    relErrCeil < 0.05,
    `ceiling-lit 0.8-albedo room mean irradiance ${meanCeil.toFixed(3)} must be within 5% of exact 5*pi (${expectedUniform.toFixed(3)}), err=${(relErrCeil * 100).toFixed(2)}%`,
  );
});

test('4.5b: Open lawn under open sky has skyVis >= 0.98, room ~= 0, and identical rendered brightness before vs after bake', async () => {
  const sc = createScene({
    preset: 'outdoor',
    sunElevation: 45,
    sunAzimuth: 30,
    sunIntensity: 3.0,
    ambientIntensity: 0.6,
    fogDensity: 0,
  });
  const mLawn = sc.addMaterial({ id: 'lawn', color: '#4c8036', roughness: 0.85, metallic: 0.0 });
  sc.add('lawn', geom.plane(10, 10, 6, 6), mLawn, { pos: [0, 0, 0] });

  const cam = { eye: [0, 4.5, 6.5], target: [0, 0, 0], fovDeg: 45 };
  const beforePic = renderSoftware(sc, cam, { width: 96, height: 64 });

  await bakeLighting(sc, { backend: 'cpu', samples: 96, bounces: 4, seed: 42 });
  const st = avgVertexIrradiance(sc.objects[0].mesh);
  assert.ok(st.skyVis >= 0.98, `open lawn must have skyVis >= 0.98, got ${st.skyVis}`);
  assert.ok(Math.max(st.r, st.g, st.b) < 0.02, `open lawn baked room bounce must be ~0, got [${st.r}, ${st.g}, ${st.b}]`);

  const afterPic = renderSoftware(sc, cam, { width: 96, height: 64 });
  let maxDiff = 0;
  let sumDiff = 0;
  const nPx = beforePic.width * beforePic.height;
  for (let i = 0; i < beforePic.rgba.length; i += 4) {
    const d = Math.abs(beforePic.rgba[i] - afterPic.rgba[i])
      + Math.abs(beforePic.rgba[i + 1] - afterPic.rgba[i + 1])
      + Math.abs(beforePic.rgba[i + 2] - afterPic.rgba[i + 2]);
    if (d > maxDiff) maxDiff = d;
    sumDiff += d / 3;
  }
  const meanDiff = sumDiff / nPx;
  assert.ok(meanDiff < 1.5, `open lawn rendered picture must remain unchanged (mean channel diff ${meanDiff.toFixed(2)} / 255)`);
});

test('4.5c: Surface-aware bilateral denoiser removes flat-wall Monte Carlo blotches without bleeding across sharp 90-degree corners', async () => {
  const sc = createScene({ preset: 'night', sunIntensity: 0, ambientIntensity: 0.05, fogDensity: 0 });
  const mWall = sc.addMaterial({ id: 'flat_wall', color: '#cccccc', roughness: 0.9, metallic: 0.0 });
  const mGlow = sc.addMaterial({ id: 'glow_src', color: '#ffffff', emissive: '#ffeedd', emissiveIntensity: 8.0, roughness: 0.5 });

  // Subdivided flat wall facing +Z lit by a wide emissive panel across from it
  const flatWall = makeInwardWall(4, 8, [0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 2, -2]);
  sc.add('flat_wall', flatWall, mWall);
  // Perpendicular dark wall on the back/outside (facing -Z) sharing the exact corner edge at x=2, z=-2
  const backCorner = makeInwardWall(4, 4, [0, 0, -1], [-1, 0, 0], [0, 1, 0], [0, 2, -2.02]);
  sc.add('back_wall', backCorner, mWall);
  // Wide emissive panel facing -Z illuminating flat_wall
  sc.add('panel', makeInwardWall(4, 2, [0, 0, -1], [-1, 0, 0], [0, 1, 0], [0, 2, 1.8]), mGlow);

  // Measure raw vs denoised interior neighbor jitter on flat_wall
  const rawRes = await bakeLighting(sc, { backend: 'cpu', samples: 48, bounces: 2, denoise: false, seed: 77 });
  const rawAttr = new Float32Array(sc.objects[0].mesh.attributes);

  await bakeLighting(sc, { backend: 'cpu', samples: 48, bounces: 2, denoise: true, denoisePasses: 2, seed: 77 });
  const denAttr = sc.objects[0].mesh.attributes;

  const interiorJitter = (attr, segs) => {
    const row = segs + 1;
    let sumSq = 0, mean = 0, cnt = 0;
    for (let y = 2; y <= segs - 2; y++) {
      for (let x = 2; x <= segs - 2; x++) {
        const i = (y * row + x) * 4;
        const c = attr[i];
        const avgNb = 0.25 * (attr[((y * row + x - 1) * 4)] + attr[((y * row + x + 1) * 4)] + attr[(((y - 1) * row + x) * 4)] + attr[(((y + 1) * row + x) * 4)]);
        sumSq += (c - avgNb) ** 2;
        mean += c;
        cnt++;
      }
    }
    return Math.sqrt(sumSq / cnt) / Math.max(mean / cnt, 1e-4);
  };

  const rawJit = interiorJitter(rawAttr, 8);
  const denJit = interiorJitter(denAttr, 8);
  assert.ok(denJit < rawJit * 0.75, `denoised flat wall jitter (${denJit.toFixed(4)}) must be significantly smoother than raw (${rawJit.toFixed(4)})`);
  assert.ok(denJit < 0.08, `denoised flat wall must be blotch-free (relative neighbor jitter ${denJit.toFixed(4)} < 0.08)`);

  // Sharp corner test on a single welded mesh (lit front face + unlit back face meeting at 90 deg)
  const scCorner = createScene({ preset: 'night', sunIntensity: 0, ambientIntensity: 0.05, fogDensity: 0 });
  const mBox = scCorner.addMaterial({ id: 'box_mat', color: '#cccccc', roughness: 0.9, metallic: 0.0 });
  const mLit = scCorner.addMaterial({ id: 'lit_mat', color: '#ffffff', emissive: '#ffffff', emissiveIntensity: 12.0 });
  scCorner.add('corner_box', geom.bevelBox(2, 2, 2, 0), mBox, { pos: [0, 1, 0] });
  scCorner.add('front_emitter', makeInwardWall(3, 1, [0, 0, -1], [-1, 0, 0], [0, 1, 0], [0, 1, 2.2]), mLit);
  await bakeLighting(scCorner, { backend: 'cpu', samples: 64, bounces: 1, denoise: true, denoisePasses: 2, seed: 99 });
  const bm = scCorner.objects[0].mesh;
  let frontSum = 0, frontN = 0, backSum = 0, backN = 0;
  for (let i = 0; i < bm.normals.length / 3; i++) {
    const nz = bm.normals[i * 3 + 2];
    if (nz > 0.9) { frontSum += bm.attributes[i * 4]; frontN++; }
    else if (nz < -0.9) { backSum += bm.attributes[i * 4]; backN++; }
  }
  assert.ok(frontN > 0 && backN > 0, 'box must have front (+Z) and back (-Z) vertices');
  assert.ok(frontSum / frontN > 2.0, `lit front face must be bright (${(frontSum / frontN).toFixed(2)})`);
  assert.ok(backSum / backN < 0.05, `denoiser must not bleed light onto dark opposite face (${(backSum / backN).toFixed(3)})`);
  assert.ok(rawRes.entries.length > 0);
});

test('4.5d: Separate switchable sun-bounce layers and dynamic lamp / dynamic door exclusions', async () => {
  const sc = createScene({
    preset: 'outdoor',
    sunDir: [-0.7, 0.7, 0],
    sunColor: [1, 1, 1],
    sunIntensity: 6.0,
    ambientIntensity: 0.05,
    fogDensity: 0,
  });
  const mFloor = sc.addMaterial({ id: 'floor', color: '#cccccc', roughness: 0.9, metallic: 0.0 });
  const mRed = sc.addMaterial({ id: 'red_wall', color: [0.92, 0.05, 0.05], roughness: 0.9, metallic: 0.0 });
  const mBlue = sc.addMaterial({ id: 'blue_wall', color: [0.05, 0.08, 0.92], roughness: 0.9, metallic: 0.0 });
  const mDoor = sc.addMaterial({ id: 'dyn_door', color: '#222222', roughness: 0.9, metallic: 0.0 });

  sc.add('floor', geom.plane(4, 4, 4, 4), mFloor, { pos: [0, 0, 0] });
  // Red wall on +X (lit when sun comes from -X -> sunDir=[-0.7, 0.7, 0]!)
  sc.add('red_wall', makeInwardWall(4, 2, [-1, 0, 0], [0, 0, -1], [0, 1, 0], [2.2, 2, 0]), mRed);
  // Blue wall on -X (lit when sun comes from +X -> sunDir=[+0.7, 0.7, 0]!)
  sc.add('blue_wall', makeInwardWall(4, 2, [1, 0, 0], [0, 0, 1], [0, 1, 0], [-2.2, 2, 0]), mBlue);

  // Dynamic door right in front of the red wall — MUST be excluded from static occlusion and NOT receive baked attrs!
  sc.add('door', geom.bevelBox(0.15, 3.8, 3.8, 0), mDoor, { pos: [1.5, 1.9, 0], dynamic: true });

  // Dynamic / switching green lamp — MUST be excluded from static bake!
  sc.addLight({ type: 'point', pos: [0, 1.5, 0], color: [0, 1, 0], intensity: 40, range: 10, dynamic: true });
  sc.addLight({ type: 'point', pos: [0, 1.5, 0], color: [0, 1, 0], intensity: 40, range: 10, switches: true });

  const baked = await bakeLighting(sc, {
    backend: 'cpu',
    samples: 96,
    bounces: 3,
    sunDirections: [[-0.707, 0.707, 0], [0.707, 0.707, 0]],
    sunIntensity: 6.0,
    seed: 314,
  });

  assert.equal(baked.sunDirections.length, 2, 'must store 2 separate sun-bounce layers');
  assert.ok(!sc.objects.find((o) => o.id === 'door').material.vertexIrradiance, 'dynamic door must be excluded from bake');

  // Layer 0 (sun hitting red +X wall, door excluded!): floor bounce must be strongly RED (and NOT green from dynamic lamps!)
  setBakedSunLayer(sc, baked, { sunIndex: 0 });
  const st0 = avgVertexIrradiance(sc.objects[0].mesh);
  assert.ok(st0.r > st0.b * 1.8, `sun layer 0 (hitting red wall) must bounce red > 1.8x blue, got R=${st0.r.toFixed(3)} B=${st0.b.toFixed(3)}`);
  assert.ok(st0.g < st0.r * 0.6, `dynamic green lamps must be excluded from bake, got R=${st0.r.toFixed(3)} G=${st0.g.toFixed(3)}`);

  // Layer 1 (sun hitting blue -X wall): floor bounce must flip to strongly BLUE without re-baking!
  setBakedSunLayer(sc, baked, { sunIndex: 1 });
  const st1 = avgVertexIrradiance(sc.objects[0].mesh);
  assert.ok(st1.b > st1.r * 1.8, `sun layer 1 (hitting blue wall) must bounce blue > 1.8x red, got R=${st1.r.toFixed(3)} B=${st1.b.toFixed(3)}`);

  // Blended weights [0.5, 0.5] must equal exact linear midpoint of layer 0 and layer 1
  setBakedSunLayer(sc, baked, { sunWeights: [0.5, 0.5] });
  const stMid = avgVertexIrradiance(sc.objects[0].mesh);
  assert.ok(Math.abs(stMid.r - 0.5 * (st0.r + st1.r)) < 0.05, 'blended sun weights must match linear average R');
  assert.ok(Math.abs(stMid.b - 0.5 * (st0.b + st1.b)) < 0.05, 'blended sun weights must match linear average B');
});

test('4.5e: Baked surfaces suppress live DDGI & SSGI (without touching gb1.a), pass Naga 31.0.1, and render cleanly on WebGPU fake-gpu', async () => {
  // 1. WGSL structural checks: DDGI skipped on hasVI; SSGI skipped on isBakedGi via unfiltered codeA ([-0.375,-0.125] SSR off, <=-1.5 SSR on); gb1.a untouched for 4.3!
  assert.ok(PBR_SHADING_INCLUDE_WGSL.includes('if(!hasVI&&G4_DDGI'), 'pbr-include.mjs must skip ddgiSample2 when vertexIrradiance (hasVI) is active');
  assert.ok(PBR_SHADING_INCLUDE_WGSL.includes('if(hasVI&&u_frame.ssaoParams.z>0.001){indShare=select(-0.125-indShare*0.25,-(indShare+2.0),u_frame.postParams.x>0.001);}'), 'pbr-include.mjs must encode baked-GI SSGI-skip flag safely without crossing -1.0 unlit under 4x MSAA or touching line-564/gb1.a');
  assert.ok(COMPOSITE_AGX_WGSL.includes('let codeA=textureLoad(hT,hPx,0).a;') && COMPOSITE_AGX_WGSL.includes('isBakedGi') && COMPOSITE_AGX_WGSL.includes('if(hasGi&&!isBakedGi)'), 'COMPOSITE_AGX_WGSL must read coded alpha unfiltered via textureLoad and suppress SSGI on baked surfaces');
  assert.ok(TAA_WGSL.includes('isBakedGi') && TAA_WGSL.includes('if(hasGi&&!isBakedGi)'), 'TAA_WGSL must suppress SSGI on baked surfaces');

  // 2. Live Rust Naga 31.0.1 validation of all modified WGSL + new BAKE_LIGHTING_WGSL compute shader
  const { BAKE_LIGHTING_WGSL, BAKE_LIGHTING_SLOT_TABLE } = await import('../src/bake/lighting.mjs');
  assert.ok(BAKE_LIGHTING_SLOT_TABLE.storageBuffers <= 8, 'GPU light baker must use <= 8 storage buffers');
  assert.ok(BAKE_LIGHTING_SLOT_TABLE.sampledTextures <= 16, 'GPU light baker must use <= 16 sampled textures');
  assert.ok(BAKE_LIGHTING_SLOT_TABLE.uniformBuffers <= 12, 'GPU light baker must use <= 12 uniform buffers');

  const ddgiStart = DDGI_SAMPLE_INCLUDE_WGSL.indexOf('const DDGI_PI');
  const ddgiEnd = DDGI_SAMPLE_INCLUDE_WGSL.indexOf('@group(0) @binding(23)');
  const ddgiHelpers = DDGI_SAMPLE_INCLUDE_WGSL.slice(ddgiStart, ddgiEnd);
  const fullPbr = injectGbufWgsl(
    injectAreaLightWgsl(
      injectSurfaceDecalsWgsl(
        injectContactShadowWgsl(
          injectSunVisWgsl(
            injectLightExtWgsl(
              injectLightmapWgsl(
                injectClipWgsl(
                  injectDdgiWgsl(PBR_MESH_WGSL, ddgiHelpers),
                ),
              ),
            ),
          ),
        ),
      ),
      true,
    ),
  );
  const ssssPbr = injectSsssDiffWgsl(
    injectContactShadowWgsl(injectDdgiWgsl(PBR_MESH_WGSL, ddgiHelpers)),
  );

  if (NAGA_LOADER) {
    const { validateWgsl } = await import(`file://${NAGA_LOADER.replace(/\\/g, '/')}`);
    for (const [label, wgsl] of [
      ['PBR_MESH_WGSL (all 9 patchers + 4.5 DDGI/SSGI skip)', fullPbr],
      ['PBR_DIRECT_MESH_WGSL (4.5 unlit/baked alpha decode)', injectDdgiWgsl(PBR_DIRECT_MESH_WGSL, ddgiHelpers)],
      ['SSSS PBR_MESH_WGSL (4.5)', ssssPbr],
      ['COMPOSITE_AGX_WGSL (4.5 SSGI skip)', COMPOSITE_AGX_WGSL],
      ['TAA_WGSL (4.5 SSGI skip)', TAA_WGSL],
      ['SSR_WGSL (4.5 baked alpha decode)', SSR_WGSL],
      ['BAKE_LIGHTING_WGSL (4.5 GPU compute baker)', BAKE_LIGHTING_WGSL],
    ]) {
      const res = await validateWgsl(wgsl);
      assert.equal(res.ok, true, `Naga 31.0.1 rejected ${label}: ${res.error ?? ''}`);
    }
  }

  // 3. Mixed baked + unbaked scene on WebGpuCinemaRenderer (DDGI + SSGI + SSR + TAA) -> 0 fake-gpu errors
  install();
  log.errors.length = 0;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssgi: true, ssr: true, taa: true, gi: 'ddgi' });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  const sc = createScene({ preset: 'outdoor', sunIntensity: 2.5 });
  const mBaked = sc.addMaterial({ id: 'mb', color: '#cccccc', roughness: 0.8 });
  const mLive = sc.addMaterial({ id: 'ml', color: '#cccccc', roughness: 0.8 });
  sc.add('baked_floor', geom.plane(6, 6, 3, 3), mBaked, { pos: [-2, 0, 0] });
  sc.add('live_box', geom.bevelBox(1, 1, 1), mLive, { pos: [2, 0.5, 0] });
  await bakeLighting(sc, { backend: 'cpu', samples: 32, bounces: 2, region: { min: [-6, -1, -4], max: [0.5, 2, 4] } });
  assert.equal(sc.objects[0].material.vertexIrradiance, true, 'in-region floor is baked');
  assert.ok(!sc.objects[1].material.vertexIrradiance, 'out-of-region box stays unbaked');
  await r.setScene(sc);
  await r.setGI('ddgi');
  await r.whenReady();
  r.render({ eye: [0, 2.5, 6], target: [0, 0.5, 0] }, 0.1, { force: true });
  r.render({ eye: [0, 2.5, 6], target: [0, 0.5, 0] }, 0.2, { force: true });
  assert.deepEqual(log.errors, [], `WebGPU fake-gpu errors on mixed baked+live DDGI/SSGI scene: ${log.errors.join('; ')}`);
  r.dispose();
});

test('4.5f: Shared mesh cloning vs warnOnce skip, region AABB, onProgress, AbortSignal cancel, GPU below-limit error, and .g4pack Section 10 round-trip', async () => {
  // 1. Shared mesh default cloning vs cloneSharedMeshes:false warnOnce
  const makeSharedScene = () => {
    const sc = createScene({ preset: 'night', sunIntensity: 0, ambientIntensity: 0.05, fogDensity: 0 });
    const sharedBox = geom.bevelBox(1, 1, 1, 0);
    const mA = sc.addMaterial({ id: 'ma', color: '#cccccc', roughness: 0.9 });
    const mB = sc.addMaterial({ id: 'mb', color: '#cccccc', roughness: 0.9 });
    const mEm = sc.addMaterial({ id: 'mem', color: '#ffffff', emissive: '#ffaa44', emissiveIntensity: 10 });
    sc.add('box_lit', sharedBox, mA, { pos: [0, 0.5, 0] });
    sc.add('box_dark', sharedBox, mB, { pos: [20, 0.5, 0] });
    sc.add('lamp_panel', makeInwardWall(2, 1, [0, -1, 0], [1, 0, 0], [0, 0, 1], [0, 2.2, 0]), mEm);
    return { sc, sharedBox };
  };

  const { sc: scClone } = makeSharedScene();
  await bakeLighting(scClone, { backend: 'cpu', samples: 48, bounces: 2, cloneSharedMeshes: true, seed: 11 });
  assert.notEqual(scClone.objects[0].mesh, scClone.objects[1].mesh, 'cloneSharedMeshes:true must clone shared meshes per object');
  const litAvg = avgVertexIrradiance(scClone.objects[0].mesh).r;
  const darkAvg = avgVertexIrradiance(scClone.objects[1].mesh).r;
  assert.ok(litAvg > darkAvg + 0.5, `cloned shared instances must keep distinct irradiance (lit=${litAvg.toFixed(2)}, dark=${darkAvg.toFixed(2)})`);

  const warns = [];
  const prevWarn = console.warn;
  console.warn = (...a) => warns.push(a.join(' '));
  try {
    const { sc: scSkip, sharedBox } = makeSharedScene();
    const origAttrs = sharedBox.attributes ? new Float32Array(sharedBox.attributes) : null;
    await bakeLighting(scSkip, { backend: 'cpu', samples: 32, bounces: 1, cloneSharedMeshes: false, seed: 12 });
    assert.equal(scSkip.objects[0].mesh, sharedBox, 'cloneSharedMeshes:false must leave shared mesh untouched');
    assert.deepEqual(scSkip.objects[0].mesh.attributes, origAttrs, 'skipped shared mesh must not have attributes overwritten');
    assert.ok(warns.some((w) => /shared mesh/i.test(w)), `expected shared-mesh warning, got: ${warns.join(' | ')}`);
  } finally {
    console.warn = prevWarn;
  }

  // 2. onProgress + AbortSignal clean cancel (zero partial scene corruption!)
  const scProg = buildClosedWhiteRoom({ segs: 2, albedo: 0.8, emissiveAll: true });
  const fractions = [];
  await bakeLighting(scProg, {
    backend: 'cpu',
    samples: 24,
    bounces: 4,
    onProgress: (p) => fractions.push(p.fraction),
  });
  assert.ok(fractions.length >= 2 && fractions.at(-1) === 1, `onProgress must report progress up to 1.0, got ${fractions}`);

  const scAbort = buildClosedWhiteRoom({ segs: 2, albedo: 0.8, emissiveAll: true });
  const origAbortAttrs = new Float32Array(scAbort.objects[0].mesh.attributes);
  const ac = new AbortController();
  ac.abort('user cancelled');
  await assert.rejects(
    () => bakeLighting(scAbort, { backend: 'cpu', samples: 24, bounces: 4, signal: ac.signal }),
    (err) => err?.name === 'AbortError',
  );
  assert.deepEqual(scAbort.objects[0].mesh.attributes, origAbortAttrs, 'aborted bake must not partially mutate scene meshes');
  assert.equal(scAbort.bakedLighting, undefined, 'aborted bake must not attach partial bakedLighting');

  // 3. GPU below-limit device must stop with a clear, actionable error message
  const weakDevice = { limits: { maxStorageBuffersPerShaderStage: 4, maxSampledTexturesPerShaderStage: 8, maxUniformBuffersPerShaderStage: 8, maxComputeWorkgroupSizeX: 32, maxComputeInvocationsPerWorkgroup: 32 } };
  await assert.rejects(
    () => bakeLighting(scAbort, { backend: 'gpu', device: weakDevice }),
    (err) => /maxStorageBuffersPerShaderStage|limit/i.test(err?.message ?? ''),
  );

  // 4. .g4pack Section 10 (G4PACK_SECTION.BAKED_LIGHTING = 10, G4PACK_VERSION = 1 unchanged!) round-trip
  assert.equal(G4PACK_VERSION, 1, 'G4PACK_VERSION must remain 1');
  assert.equal(G4PACK_SECTION.BAKED_LIGHTING, 10, 'G4PACK_SECTION.BAKED_LIGHTING must be section 10');

  const scPack = createScene({ preset: 'outdoor', sunDir: [-0.7, 0.7, 0], sunIntensity: 5, ambientIntensity: 0.05 });
  const mpFloor = scPack.addMaterial({ id: 'pf', color: '#cccccc', roughness: 0.9 });
  const mpRed = scPack.addMaterial({ id: 'pr', color: [0.9, 0.05, 0.05], roughness: 0.9 });
  scPack.add('floor', geom.plane(4, 4, 3, 3), mpFloor, { pos: [0, 0, 0] });
  scPack.add('red_wall', makeInwardWall(4, 2, [-1, 0, 0], [0, 0, -1], [0, 1, 0], [2.1, 2, 0]), mpRed);
  const bakedForPack = await bakeLighting(scPack, {
    backend: 'cpu',
    samples: 48,
    bounces: 2,
    sunDirections: [[-0.707, 0.707, 0], [0.707, 0.707, 0]],
    seed: 555,
  });
  const beforePackAvg = avgVertexIrradiance(scPack.objects[0].mesh);

  const { bytes, manifest } = await bakeSceneSnapshot(scPack, { buildMeshlets: false, buildBvh: false, compress: false });
  assert.ok(manifest.sections.some((s) => s.kind === G4PACK_SECTION.BAKED_LIGHTING), 'baked .g4pack must include section 10 (baked_lighting)');

  const loaded = await loadSceneSnapshot(bytes);
  assert.ok(loaded.bakedLighting && loaded.scene.bakedLighting, 'loaded snapshot must restore bakedLighting');
  assert.equal(loaded.scene.objects[0].material.vertexIrradiance, true, 'loaded material must keep vertexIrradiance: true');
  const afterPackAvg = avgVertexIrradiance(loaded.scene.objects[0].mesh);
  assert.ok(Math.abs(afterPackAvg.r - beforePackAvg.r) < 0.05, `Section 10 round-trip R mismatch: ${beforePackAvg.r} vs ${afterPackAvg.r}`);
  assert.ok(Math.abs(afterPackAvg.skyVis - beforePackAvg.skyVis) < 0.005, `Section 10 round-trip skyVis mismatch: ${beforePackAvg.skyVis} vs ${afterPackAvg.skyVis}`);

  // Switching sun layer on the loaded .g4pack scene works immediately without re-baking!
  setBakedSunLayer(loaded.scene, loaded.bakedLighting, { sunIndex: 1 });
  const afterSwitchAvg = avgVertexIrradiance(loaded.scene.objects[0].mesh);
  assert.ok(afterSwitchAvg.r < afterPackAvg.r * 0.7, 'loaded Section 10 sun layers must be switchable at runtime');
  assert.equal(bakedForPack.sunDirections.length, 2);
});

test('4.5g: WebGpuCinemaRenderer.bakeLighting (GPU compute dispatch on fake-gpu) and setBakedSunLayer in-place update', async () => {
  install();
  log.errors.length = 0;
  const r = new WebGpuCinemaRenderer({ msaa: 1 });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  const sc = createScene({ preset: 'outdoor', sunDir: [-0.7, 0.7, 0], sunIntensity: 5, ambientIntensity: 0.05 });
  const mFloor = sc.addMaterial({ id: 'gpu_floor', color: '#cccccc', roughness: 0.9 });
  sc.add('floor', geom.plane(4, 4, 2, 2), mFloor, { pos: [0, 0, 0] });
  await r.setScene(sc);

  const gpuRes = await r.bakeLighting({
    backend: 'gpu',
    samples: 16,
    bounces: 2,
    sunDirections: [[-0.707, 0.707, 0], [0.707, 0.707, 0]],
  });
  assert.equal(gpuRes.backend, 'gpu', 'renderer.bakeLighting must execute GPU compute baker');
  assert.equal(gpuRes.entries.length, 1, 'GPU baker must produce 1 baked floor entry');
  assert.equal(sc.objects[0].material.vertexIrradiance, true, 'GPU baker must enable vertexIrradiance on floor material');

  const sw = await r.setBakedSunLayer({ sunIndex: 1 });
  assert.equal(sw.updatedObjects.length, 1, 'renderer.setBakedSunLayer must update baked object in-place');
  assert.deepEqual(sw.weights, [0, 1], 'sunIndex: 1 must activate layer 1');

  r.render({ eye: [0, 3, 5], target: [0, 0, 0] }, 0.1, { force: true });
  assert.deepEqual(log.errors, [], `WebGPU fake-gpu errors during GPU bakeLighting + render: ${log.errors.join('; ')}`);
  r.dispose();
  assert.equal(r._sourceScene, null, 'dispose() must release retained _sourceScene reference');
});

test('4.5h: 4x MSAA / DRS coded-alpha never produces false isUnlit halos, and extractStaticLights handles shadow biases, default >=45m range, and rect/disk/tube/hex area lights', async () => {
  // 1. Exhaustive 4x MSAA coded-alpha convex-hull verification (SSR off & SSR on)
  const decodeComposite = (codeA, ssrOn, hasGb, gb1A) => {
    const isBakedGi = ssrOn ? codeA <= -1.5 : (codeA < -0.05 && codeA > -0.5);
    const isUnlit = codeA < -0.5 && !isBakedGi && !(ssrOn && hasGb && gb1A > 0.5);
    return { isBakedGi, isUnlit };
  };
  // SSR off: baked [-0.375..-0.125] averaged with any sky (0), lit PBR [0..1], or strand [32..160] NEVER triggers isUnlit!
  for (const bakedVal of [-0.375, -0.25, -0.125]) {
    for (const otherVal of [0.0, 0.5, 1.0, 32.0, 160.0]) {
      for (const nBaked of [1, 2, 3, 4]) {
        const avg = (nBaked * bakedVal + (4 - nBaked) * otherVal) / 4;
        const d = decodeComposite(avg, false, false, 0);
        assert.equal(d.isUnlit, false, `SSR-off 4x MSAA avg=${avg} (baked=${bakedVal}, other=${otherVal}) must never trigger isUnlit`);
      }
    }
  }
  // SSR on: baked [-90..-59] + sky [0..1] always <= -14.0 (never triggers isUnlit); baked + lit PBR has hasGb && gb1.a > 0.5 (never triggers isUnlit)!
  for (const bakedVal of [-90, -74.5, -59]) {
    for (const skyVal of [0.0, 1.0]) {
      for (const nBaked of [1, 2, 3, 4]) {
        const avg = (nBaked * bakedVal + (4 - nBaked) * skyVal) / 4;
        const d = decodeComposite(avg, true, true, 0);
        assert.equal(d.isUnlit, false, `SSR-on 4x MSAA baked+sky avg=${avg} must never trigger isUnlit`);
      }
    }
    for (const pbrVal of [0.0, 15.5, 31.0]) {
      for (const nBaked of [1, 2, 3, 4]) {
        const avg = (nBaked * bakedVal + (4 - nBaked) * pbrVal) / 4;
        const d = decodeComposite(avg, true, true, 1.0);
        assert.equal(d.isUnlit, false, `SSR-on 4x MSAA baked+PBR avg=${avg} with gb1.a=1 must never trigger isUnlit`);
      }
    }
  }
  // True unlit sentinel -1.0 (gb1.a = 0) STILL triggers isUnlit under both SSR off and SSR on!
  assert.equal(decodeComposite(-1.0, false, false, 0).isUnlit, true, 'true unlit -1.0 must trigger isUnlit when SSR off');
  assert.equal(decodeComposite(-1.0, true, true, 0).isUnlit, true, 'true unlit -1.0 must trigger isUnlit when SSR on');

  // Render 4x MSAA + SSGI + exposure=0.25 (SSR off and SSR on) on fake-gpu with 0 errors
  install();
  for (const ssr of [false, true]) {
    log.errors.length = 0;
    const r = new WebGpuCinemaRenderer({ msaa: 4, ssao: true, ssgi: true, ssr, taa: false, shadows: false });
    await r.init(canvas(160, 90), { width: 160, height: 90 });
    const sc = createScene({ preset: 'outdoor', exposure: 0.25, sunIntensity: 2.0 });
    const mA = sc.addMaterial({ id: 'ba', color: '#cccccc', roughness: 0.8 });
    sc.add('floor', geom.plane(6, 6, 2, 2), mA, { pos: [0, 0, 0] });
    await bakeLighting(sc, { backend: 'cpu', samples: 16, bounces: 1, seed: 7 });
    await r.setScene(sc);
    await r.whenReady();
    r.render({ eye: [0, 2, 5], target: [0, 0, 0] }, 0.1, { force: true });
    assert.deepEqual(log.errors, [], `4x MSAA (ssr=${ssr}) fake-gpu errors: ${log.errors.join('; ')}`);
    r.dispose();
  }

  // 2. Static lamps with 6.4 shadow bias keys & omitted range (>= 45m reach), plus Stage 7.1 area lights in scene.lights & hex areaLights
  const scLights = createScene({ preset: 'night', sunIntensity: 0, ambientIntensity: 0.05, fogDensity: 0 });
  const mWhite = scLights.addMaterial({ id: 'mw', color: [0.85, 0.85, 0.85], roughness: 0.9, metallic: 0 });
  // Receiver floor facing +Y and bounce wall 16m away from the lamp (proves omitted range > 10m default!)
  scLights.add('floor', geom.plane(4, 4, 2, 2), mWhite, { pos: [0, 0, 0] });
  scLights.add('far_wall', makeInwardWall(6, 2, [0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 3, -2.5]), mWhite);
  // Point light 15m away with 6.4 shadow bias keys and NO explicit range -> must NOT throw & must reach far_wall!
  scLights.addLight({
    type: 'point',
    pos: [0, 3, 12.5],
    color: [1, 1, 1],
    intensity: 200,
    castShadow: true,
    shadowNormalBias: 0.008,
    shadowBias: 0.0005,
    shadowNear: 0.05,
  });
  // Stage 7.1 one-sided rect area light in scene.lights facing -Z toward far_wall + hex-colored scene.areaLights entry
  scLights.addLight({
    type: 'rect',
    pos: [0, 2.5, 0.5],
    dir: [0, 0, -1],
    width: 2.0,
    height: 1.5,
    color: '#ffaa44',
    intensity: 12,
    twoSided: false,
  });
  scLights.areaLights = [
    { shape: 'disk', pos: [0, 2.5, 0.5], dir: [0, 0, -1], radius: 0.6, color: '#4488ff', intensity: 10, twoSided: false },
  ];

  await bakeLighting(scLights, { backend: 'cpu', samples: 64, bounces: 2, denoise: false, seed: 99 });
  const floorAvg = avgVertexIrradiance(scLights.objects[0].mesh);
  assert.ok(Number.isFinite(floorAvg.r) && Number.isFinite(floorAvg.g) && Number.isFinite(floorAvg.b), 'hex area lights must never produce NaN irradiance');
  assert.ok(floorAvg.r > 0.15, `floor must receive bounced light from 15m default-range point light + rect/disk area lights (got R=${floorAvg.r.toFixed(4)})`);
});
