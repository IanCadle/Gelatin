import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createScene, defineMaterial, geom, mountViewer, packCompactScatter, packCompactScatterFlat, unpackCompactScatter } from '../src/index.mjs';
import { COMPACT_SCATTER_BYTES } from '../src/core/index.mjs';
import { bakeSceneSnapshot, loadSceneSnapshot, inspectG4Pack, G4PACK_VERSION, G4PACK_SECTION } from '../src/bake/index.mjs';
import { encodeG4Pack, encodeUtf8 } from '../src/bake/format.mjs';
import { renderSoftware } from '../src/viewer/software.mjs';
import { readScatter } from '../src/viewer/fallback.mjs';
import { webgl2Canvas } from './helpers/fake-webgl2.mjs';
import { openPage } from './helpers/page.mjs';
openPage();
import { SCATTER_WGSL, buildLeanDirectPbrWgsl, traitBits } from '../src/gpu/pbr-include.mjs';
import {
  PBR_SCATTER_WGSL,
  PBR_SCATTER_DIRECT_WGSL,
  LEAF_SCATTER_WGSL,
  SHADOW_SCATTER_WGSL,
  SHADOW_SCATTER_RANGE_WGSL,
  PICK_SCATTER_WGSL,
  buildCustomFieldPbrWgsl,
  buildDisplacedShadowWgsl,
  buildDisplacedPickWgsl,
} from '../src/gpu/extra-shaders.mjs';

test('7.8a (F46): packCompactScatter & packCompactScatterFlat pack tint + bend + float [0, 1] and int seeds together while keeping bend=0 when omitted on tinted records', () => {
  assert.equal(COMPACT_SCATTER_BYTES, 32);

  // 1. Float seeds in [0, 1] + simultaneous tint & bend + tinted-without-bend
  const buf = packCompactScatter([
    { pos: [0, 0, 0], tint: [0.8, 0.3, 0.1], bend: 0.65, seed: 0.37 },
    { pos: [1, 0, 0], tint: '#22aa66', bend: 0.25, seed: 0.85 },
    { pos: [2, 0, 0], tint: [1.0, 0.0, 0.0], seed: 0.5 },             // tinted WITHOUT bend -> MUST stay bend=0
    { pos: [3, 0, 0], bend: 0.4, seed: 0.73 },                        // untinted with float seed in (0, 1)
    { pos: [4, 0, 0], tint: [0.2, 0.4, 0.9], bend: 1.0, seed: 1.0 },  // upper endpoint of [0, 1]
    { pos: [5, 0, 0], tint: [0.5, 0.5, 0.5], bend: 0.0, seed: 0.0 },  // lower endpoint of [0, 1]
  ]);
  const out = unpackCompactScatter(buf);
  assert.equal(out.length, 6);

  // Record 0: tint + bend + float seed 0.37
  assert.ok(out[0].tint, 'record 0 preserves tint');
  assert.ok(Math.abs(out[0].tint[0] - 0.8) <= 1 / 31 && Math.abs(out[0].tint[1] - 0.3) <= 1 / 31 && Math.abs(out[0].tint[2] - 0.1) <= 1 / 31);
  assert.ok(Math.abs(out[0].bend - 0.65) <= 1 / 255 + 1e-6, `record 0 must preserve bend=0.65 alongside tint (got ${out[0].bend})`);
  assert.ok(Math.abs(out[0].seed / 255 - 0.37) <= 1 / 255 + 1e-6, `record 0 must preserve float seed 0.37 (got ${out[0].seed}/255)`);

  // Record 1: hex tint + bend + float seed 0.85
  assert.ok(Math.abs(out[1].tint[0] - 0x22 / 255) <= 1 / 31 && Math.abs(out[1].tint[1] - 0xaa / 255) <= 1 / 31 && Math.abs(out[1].tint[2] - 0x66 / 255) <= 1 / 31);
  assert.ok(Math.abs(out[1].bend - 0.25) <= 1 / 255 + 1e-6, `record 1 must preserve bend=0.25 alongside hex tint (got ${out[1].bend})`);
  assert.ok(Math.abs(out[1].seed / 255 - 0.85) <= 1 / 255 + 1e-6, `record 1 must preserve float seed 0.85 (got ${out[1].seed}/255)`);

  // Record 2: tinted WITHOUT bend MUST keep bend === 0
  assert.equal(out[2].bend, 0, 'tinted record without bend MUST keep bend === 0');
  assert.ok(Math.abs(out[2].seed / 255 - 0.5) <= 1 / 255 + 1e-6, `record 2 float seed 0.5 preserved (got ${out[2].seed}/255)`);
  assert.deepEqual(out[2].tint, [1, 0, 0]);

  // Record 3: untinted with float seed 0.73 MUST NOT truncate to 0
  assert.equal(out[3].tint, undefined);
  assert.ok(Math.abs(out[3].bend - 0.4) < 1e-4, `untinted bend keeps 15-bit precision (got ${out[3].bend})`);
  assert.ok(Math.abs(out[3].seed / 65535 - 0.73) < 1e-4, `untinted float seed 0.73 MUST NOT truncate to 0 (got ${out[3].seed})`);

  // Record 4 & 5: [0, 1] endpoints
  assert.equal(out[4].bend, 1, 'tinted bend=1.0');
  assert.equal(out[4].seed, 255, 'tinted float seed=1.0 maps to 255');
  assert.equal(out[5].bend, 0, 'tinted bend=0.0');
  assert.equal(out[5].seed, 0, 'tinted float seed=0.0 maps to 0');

  // Distinct float seeds never collapse to 0
  assert.ok(out[5].seed < out[0].seed && out[0].seed < out[2].seed && out[2].seed < out[1].seed && out[1].seed < out[4].seed);

  // 2. Integer seeds still round-trip cleanly (untinted 0..65535, tinted 0..255)
  const intOut = unpackCompactScatter(packCompactScatter([
    { pos: [0, 0, 0], seed: 0, bend: 0.25 },
    { pos: [1, 0, 0], seed: 1, bend: 0.5 },
    { pos: [2, 0, 0], seed: 42, bend: 0.75 },
    { pos: [3, 0, 0], seed: 7, tint: [1, 0.5, 0], bend: 0.5 },
    { pos: [4, 0, 0], seed: 200, tint: [0, 1, 0] },
  ]));
  assert.deepEqual(intOut.map((r) => r.seed), [0, 1, 42, 7, 200]);
  assert.ok(Math.abs(intOut[3].bend - 0.5) <= 1 / 255 + 1e-6);
  assert.equal(intOut[4].bend, 0);

  // 3. packCompactScatterFlat: tints + bends + float [0, 1] seeds, and tints without bends -> bend=0
  const flatBoth = unpackCompactScatter(packCompactScatterFlat({
    count: 2,
    positions: new Float32Array([0, 0, 0, 1, 2, 3]),
    tints: new Float32Array([1, 0.2, 0.4, 0.1, 0.9, 0.3]),
    bends: new Float32Array([0.8, 0.3]),
    seeds: new Float32Array([0.25, 0.75]),
  }));
  assert.ok(Math.abs(flatBoth[0].bend - 0.8) <= 1 / 255 + 1e-6, `flat tints+bends[0] preserved (got ${flatBoth[0].bend})`);
  assert.ok(Math.abs(flatBoth[1].bend - 0.3) <= 1 / 255 + 1e-6, `flat tints+bends[1] preserved (got ${flatBoth[1].bend})`);
  assert.ok(Math.abs(flatBoth[0].seed / 255 - 0.25) <= 1 / 255 + 1e-6);
  assert.ok(Math.abs(flatBoth[1].seed / 255 - 0.75) <= 1 / 255 + 1e-6);
  assert.ok(Math.abs(flatBoth[0].tint[0] - 1) <= 1 / 31 && Math.abs(flatBoth[1].tint[1] - 0.9) <= 1 / 31);

  const flatTintOnly = unpackCompactScatter(packCompactScatterFlat({
    count: 2,
    positions: new Float32Array([0, 0, 0, 1, 0, 0]),
    tints: new Uint8Array([255, 128, 0, 0, 255, 128]),
    seeds: new Float32Array([0.4, 0.9]),
  }));
  assert.equal(flatTintOnly[0].bend, 0, 'flat tints without bends MUST keep bend=0');
  assert.equal(flatTintOnly[1].bend, 0, 'flat tints without bends MUST keep bend=0');
  assert.ok(Math.abs(flatTintOnly[0].seed / 255 - 0.4) <= 1 / 255 + 1e-6);
  assert.ok(Math.abs(flatTintOnly[1].seed / 255 - 0.9) <= 1 / 255 + 1e-6);
});

test('7.8b (F46): .g4pack keeps G4PACK_VERSION=1, marks new scatter layout, round-trips tint+bend+seed, and converts legacy tinted records on load', async () => {
  assert.equal(G4PACK_VERSION, 1, 'G4PACK_VERSION MUST remain 1 per §1.2');

  const scene = createScene('outdoor');
  const tuft = geom.bevelBox(0.2, 0.8, 0.2, 0.01);
  const recs = packCompactScatter([
    { pos: [0, 0, 0], tint: [0.9, 0.4, 0.1], bend: 0.75, seed: 0.35 },
    { pos: [1, 0, 0], tint: '#33cc55', seed: 0.6 },              // bend=0
    { pos: [2, 0, 0], bend: 0.45, seed: 1234 },                  // untinted
  ]);
  scene.addScatter('grass', tuft, { id: 'gMat', color: '#ffffff' }, recs, 3);

  const baked = await bakeSceneSnapshot(scene, { compress: false });
  assert.equal(baked.manifest.scatterLayers.length, 1);
  assert.equal(baked.manifest.scatterLayers[0].recordLayout, 'tint-bend-seed', 'new .g4pack marks scatter recordLayout');

  const loaded = await loadSceneSnapshot(baked.bytes);
  const unpacked = unpackCompactScatter(loaded.scene.scatterLayers[0].records);
  assert.deepEqual(unpacked, unpackCompactScatter(recs), 'new .g4pack round-trips tint+bend+seed identically');
  assert.ok(Math.abs(unpacked[0].bend - 0.75) <= 1 / 255 + 1e-6);
  assert.equal(unpacked[1].bend, 0);
  assert.equal(unpacked[2].seed, 1234);

  // Build a legacy v1 .g4pack WITHOUT recordLayout whose tinted records carry legacy 16-bit seeds in bits 0..15
  // (bits 8..15 non-zero: 0x8000 = 32768, 0xffff = 65535, plus small seed 7 and untinted bend=0.5 seed=1234).
  const legacyRecs = new Uint8Array(4 * COMPACT_SCATTER_BYTES);
  const dv = new DataView(legacyRecs.buffer);
  const writeRec = (idx, x, w7) => {
    const at = idx * 32;
    dv.setFloat32(at, x, true);
    dv.setFloat32(at + 12, 1, true);
    dv.setInt16(at + 22, 32767, true);
    dv.setUint32(at + 28, w7 >>> 0, true);
  };
  const rgbRed = (0x8000 | (31 << 10) | (0 << 5) | 0) << 16;
  const rgbCyan = (0x8000 | (0 << 10) | (31 << 5) | 31) << 16;
  const rgbGold = (0x8000 | (31 << 10) | (24 << 5) | 0) << 16;
  writeRec(0, 0, (rgbRed | 32768) >>> 0);       // legacy tinted seed=32768 (bits 8..15 == 0x80!)
  writeRec(1, 1, (rgbCyan | 65535) >>> 0);      // legacy tinted seed=65535 (bits 8..15 == 0xff!)
  writeRec(2, 2, (rgbGold | 7) >>> 0);          // legacy tinted seed=7
  writeRec(3, 3, ((16384 << 16) | 1234) >>> 0); // legacy untinted bend~0.5, seed=1234

  const legacyManifest = structuredClone(baked.manifest);
  delete legacyManifest.scatterLayers[0].recordLayout;
  legacyManifest.scatterLayers[0].count = 4;
  legacyManifest.scatterLayers[0].records = { offset: 0, byteLength: legacyRecs.byteLength };
  const info = inspectG4Pack(baked.bytes);
  const geomSec = info.sections.find((s) => s.kind === G4PACK_SECTION.GEOM_SLAB);
  const geomBytes = baked.bytes.subarray(geomSec.offset, geomSec.offset + geomSec.storedBytes);
  const { bytes: legacyBytes } = await encodeG4Pack([
    { kind: G4PACK_SECTION.MANIFEST, bytes: encodeUtf8(JSON.stringify(legacyManifest)) },
    { kind: G4PACK_SECTION.GEOM_SLAB, bytes: geomBytes },
    { kind: G4PACK_SECTION.SCATTER_SLAB, bytes: legacyRecs },
  ], { flags: 0, compress: false });

  const loadedLegacy = await loadSceneSnapshot(legacyBytes);
  const conv = unpackCompactScatter(loadedLegacy.scene.scatterLayers[0].records);
  assert.equal(conv.length, 4);
  assert.equal(conv[0].bend, 0, 'legacy tinted record (seed=32768) MUST convert to bend=0');
  assert.deepEqual(conv[0].tint, [1, 0, 0], 'legacy tinted record 0 keeps exact RGB555 tint');
  assert.equal(conv[0].seed, 128, 'legacy tinted seed 32768 maps cleanly to phase 128/255');
  assert.equal(conv[1].bend, 0, 'legacy tinted record (seed=65535) MUST convert to bend=0');
  assert.deepEqual(conv[1].tint, [0, 1, 1], 'legacy tinted record 1 keeps exact RGB555 tint');
  assert.equal(conv[1].seed, 255, 'legacy tinted seed 65535 maps cleanly to 255');
  assert.equal(conv[2].bend, 0, 'legacy tinted record (seed=7) keeps bend=0');
  assert.equal(conv[2].seed, 7, 'legacy tinted small seed 7 stays 7');
  assert.equal(conv[3].tint, undefined, 'legacy untinted record stays untinted');
  assert.ok(Math.abs(conv[3].bend - 16384 / 32767) < 1e-6, 'legacy untinted record bend stays bit-exact');
  assert.equal(conv[3].seed, 1234, 'legacy untinted record seed stays exact');
});

test('7.8c (F46): WebGPU WGSL (Naga 31.0.1 + cold startup <= 9,000 chars), WebGL 2 GLSL & Software render tint + bend + float seed accurately', async () => {
  // 1. WGSL uses scSeed/scBend across all scatter shaders (no hardcoded bend=0 for tinted records)
  assert.ok(SCATTER_WGSL.includes('fn scSeed(') && SCATTER_WGSL.includes('fn scBend('), 'SCATTER_WGSL defines scSeed and scBend');
  assert.ok(SCATTER_WGSL.includes('scBend(r.packed.w)') && SCATTER_WGSL.includes('scSeed(r.packed.w)'), 'scWp decodes both bend and seed for tinted & untinted records');

  // Cold-boot startup shader stays <= 9,000 chars
  const coldLean = buildLeanDirectPbrWgsl(traitBits({ SKY: 1 }), false, { simpleMat: true, agxOnly: true });
  assert.ok(coldLean.length <= 9000, `cold startup shader must stay <= 9,000 chars (got ${coldLean.length})`);

  // Live Rust Naga 31.0.1 validation of ALL modified scatter WGSL shaders
  const here = dirname(fileURLToPath(import.meta.url));
  const bridgePath = resolve(here, '../../../gelatin-three-bridge/src/glsl-bridge-loader.mjs');
  const dispLocal = defineMaterial((f) => ({
    color: f.vec3(0.4, 0.7, 0.3),
    roughness: 0.7,
    positionOffset: f.vec3(0, f.sin(f.time).mul(0.05), 0),
  }));
  const dispWorld = defineMaterial((f) => ({
    color: f.vec3(0.4, 0.7, 0.3),
    roughness: 0.7,
    positionOffset: f.vec3(f.sin(f.pos.x.add(f.time)).mul(0.05), 0, 0),
    displacementSpace: 'world',
  }));
  const shaders = [
    ['PBR_SCATTER_WGSL', PBR_SCATTER_WGSL],
    ['PBR_SCATTER_DIRECT_WGSL', PBR_SCATTER_DIRECT_WGSL],
    ['LEAF_SCATTER_WGSL', LEAF_SCATTER_WGSL],
    ['SHADOW_SCATTER_WGSL', SHADOW_SCATTER_WGSL],
    ['SHADOW_SCATTER_RANGE_WGSL', SHADOW_SCATTER_RANGE_WGSL],
    ['PICK_SCATTER_WGSL', PICK_SCATTER_WGSL],
    ['LEAN_DIRECT_SCATTER', buildLeanDirectPbrWgsl(traitBits({ SKY: 1, SHADOW: 1 }), true)],
    ['FIELD_SCATTER_LOCAL', buildCustomFieldPbrWgsl(dispLocal.fieldGraph.wgsl, 'scatter')],
    ['FIELD_SCATTER_WORLD', buildCustomFieldPbrWgsl(dispWorld.fieldGraph.wgsl, 'scatter', { displacementSpace: 'world' })],
    ['DISPLACED_SHADOW_SCATTER_WORLD', buildDisplacedShadowWgsl(dispWorld.fieldGraph.wgsl, 'scatter', { displacementSpace: 'world' })],
    ['DISPLACED_PICK_SCATTER_WORLD', buildDisplacedPickWgsl(dispWorld.fieldGraph.wgsl, 'scatter', { displacementSpace: 'world' })],
  ];
  for (const [name, src] of shaders) {
    assert.ok(!src.includes('select(f32(r.packed.w>>16u)*(1.0/32767.0),0.0'), `${name} must not hardcode bend=0 on tinted records`);
  }
  if (existsSync(bridgePath)) {
    const bridge = await import(pathToFileURL(bridgePath).href);
    for (const [name, wgsl] of shaders) {
      const res = await bridge.validateWgsl(wgsl);
      assert.equal(res.ok, true, `Naga 31.0.1 failed on ${name}: ${res.error}`);
    }
  }

  // 2. WebGL 2 packs tint + bend + float seed in exact 56-byte stride and decodes bend from tWord
  const scene = createScene({ preset: 'outdoor', sunIntensity: 3.0 });
  const glCanvas = webgl2Canvas();
  const tintRed = [31 / 31, 0, 0];
  const tintMid = [23 / 31, 1 / 31, 15 / 31];
  const recs = packCompactScatter([
    { pos: [0, 0, 0], bend: 0.5, seed: 0.5 },
    { pos: [1, 0, 0], tint: [0, 0, 0], seed: 0.25 },                     // bend=0 -> legacy -1
    { pos: [2, 0, 0], tint: tintMid, bend: 0.5, seed: 0.75 },            // tint + non-zero bend!
    { pos: [3, 0, 0], tint: tintRed, bend: 1.0, seed: 1.0 },             // tint + max bend=1.0
  ]);
  const mat = scene.addMaterial({ id: 'leaf', color: '#ffffff' });
  scene.addScatter('grove', geom.bevelBox(0.3, 1.0, 0.3, 0.01), mat, recs, 4);
  const viewer = await mountViewer(glCanvas, scene, {
    preferredBackend: 'webgl2',
    strictBackend: true,
    continuous: false,
    autoFrame: false,
    camera: { eye: [1.5, 1, 8], target: [1.5, 0.5, 0] },
  });
  try {
    glCanvas.gl.calls.length = 0;
    await viewer.advance(0);
    const draw = glCanvas.gl.calls.find((c) => c.kind === 'drawElementsInstanced' && !c.framebuffer);
    assert.ok(draw, 'WebGL 2 drew scatter layer');
    const attr = draw.attribs.get(7);
    assert.equal(attr.stride, 56, 'WebGL 2 keeps exact 56-byte instance stride');
    const values = new Float32Array(attr.buffer.mem.buffer);
    // Record 0: untinted seed~0.5, bend~0.5
    assert.ok(Math.abs(values[12] - 0.5) < 0.001, `WebGL 2 untinted float seed (got ${values[12]})`);
    assert.ok(Math.abs(values[13] - 0.5) < 0.0001);
    // Record 1: tinted black bend=0 -> legacy -1, seed~0.25
    assert.ok(Math.abs(values[26] - 0.25) < 0.005, `WebGL 2 tinted float seed (got ${values[26]})`);
    assert.equal(values[27], -1, 'tinted bend=0 preserves exact legacy -1 encoding');
    // Record 2: tintMid + bend=0.5 (bend8=128) -> -(1 + rgb555 + 128*32768)
    const rgbMid = 23 * 1024 + 32 + 15;
    assert.ok(Math.abs(values[40] - 0.75) < 0.005, `WebGL 2 tinted+bent float seed (got ${values[40]})`);
    assert.equal(values[41], -(1 + rgbMid + 128 * 32768), 'WebGL 2 encodes RGB555 + bend8 losslessly in float32');
    // Record 3: tintRed + bend=1.0 (bend8=255) -> -(1 + 31*1024 + 255*32768)
    assert.equal(values[54], 1, 'WebGL 2 tinted seed=1.0 -> 1.0');
    assert.equal(values[55], -(1 + 31 * 1024 + 255 * 32768), 'WebGL 2 encodes max bend8=255 + RGB555 cleanly');
    assert.ok(draw.program.src.includes('tWord>>15u'), 'WebGL 2 vertex shader decodes bend8 from tinted word');
    assert.deepEqual(glCanvas.gl.errors, []);
  } finally {
    viewer.dispose();
  }

  // 3. Fallback readScatter normalizes tinted seed/255 & Software renders tinted scatter color
  const [grp] = readScatter(scene, scene.scatterLayers[0], 0);
  assert.ok(Math.abs(grp.instances[1].seed - 0.25) < 0.005, `readScatter normalizes tinted seed by 255 (got ${grp.instances[1].seed})`);
  assert.ok(Math.abs(grp.instances[2].bend - 128 / 255) < 1e-6, 'readScatter exposes bend on tinted instance');

  const swScene = createScene({ preset: 'studio', sunIntensity: 2.0, ambientIntensity: 0.8, windSpeed: 10 });
  swScene.addScatter('redPost', geom.bevelBox(1.2, 1.2, 1.2, 0.01), { id: 'w', color: '#ffffff', roughness: 0.9 }, packCompactScatter([{ pos: [0, 0, 0], tint: [1, 0, 0], bend: 0, seed: 0.5 }]), 1);
  const img = renderSoftware(swScene, { eye: [0, 0, 3], target: [0, 0, 0], fovDeg: 45 }, { width: 48, height: 48, time: 0 });
  const mid = (24 * 48 + 24) * 4;
  assert.ok(img.rgba[mid] > 100 && img.rgba[mid] > img.rgba[mid + 1] * 2.5 && img.rgba[mid] > img.rgba[mid + 2] * 2.5,
    `software renderer must apply scatter tint (center pixel rgb=[${img.rgba[mid]},${img.rgba[mid + 1]},${img.rgba[mid + 2]}])`);
  // Verify tinted scatter with bend > 0 sways under wind in Software while bend = 0 stays fixed
  const swBent = createScene({ preset: 'studio', sunIntensity: 2.0, ambientIntensity: 0.8, windSpeed: 12, windDir: [1, 0] });
  swBent.addScatter('bentBlade', geom.bevelBox(0.3, 2.0, 0.3, 0.01), { id: 'wb', color: '#ffffff', roughness: 0.9 }, packCompactScatter([{ pos: [0, 1.0, 0], tint: [1, 0, 0], bend: 1.0, seed: 0.35 }]), 1);
  const imgStill = renderSoftware(swScene, { eye: [0, 0, 3], target: [0, 0, 0], fovDeg: 45 }, { width: 48, height: 48, time: 1.5 });
  assert.deepEqual(imgStill.rgba, img.rgba, 'tinted scatter with bend=0 stays completely stationary under wind');
  const b0 = renderSoftware(swBent, { eye: [0, 1.0, 4], target: [0, 1.0, 0], fovDeg: 45 }, { width: 48, height: 48, time: 0 });
  const b1 = renderSoftware(swBent, { eye: [0, 1.0, 4], target: [0, 1.0, 0], fovDeg: 45 }, { width: 48, height: 48, time: 1.4 });
  let swayDiff = 0;
  for (let p = 0; p < b0.rgba.length; p += 4) if (Math.abs(b0.rgba[p] - b1.rgba[p]) > 10) swayDiff++;
  assert.ok(swayDiff > 0, `tinted scatter with bend=1.0 must sway under wind in Software (swayDiff=${swayDiff})`);
});
