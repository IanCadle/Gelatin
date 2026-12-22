// Ray-scene parity with rendered PBR scene:
// Verifies that sceneToBuffers(), CWBVH traversal, BoundedPathTracer, and CascadedDdgiSystem
// preserve and evaluate:
//   1. Per-vertex RGB(A) colours (Float32 & Uint8) interpolated via barycentrics
//   2. Base-colour textures (baseColorTexture, scene.textures, UV transforms/wrapping, sRGB->linear)
//   3. Alpha cutouts (alphaCutoff) rejecting transparent texels on closest-hit AND anyHit shadow rays
//   4. Multi-material groups (obj.groups / mesh.groups / Array.isArray(obj.material)) with shared seam vertices
//   5. Scattered layers (scene.scatterLayers / packCompactScatter) as shared instanced BLAS shapes + RGB555/seed tints
//   6. Code-made defineMaterial() (fieldGraph) procedural colours & cutout opacity baked per vertex
//   7. Explicit compute-stage slot tables strictly within WebGPU 1.0 limits (<= 8 storage, <= 16 sampled tex, <= 12 uniforms)
//      + live Rust Naga 31.0.1 validation + live DDGI & PathTracer renderer wiring + zero GPU leaks.

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

import { install, canvas, log, memory } from './helpers/fake-gpu.mjs';
import { createScene, geom, packCompactScatter, defineMaterial } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import {
  sceneToBuffers,
  traceSceneRayCpu,
  RAY_SCENE_SLOT_TABLES,
  CWBVH_TRAVERSE_WGSL,
  LBVH_MORTON_WGSL,
  LBVH_RADIX_WGSL,
  LBVH_BUILD_WGSL,
  LBVH_REFIT_WGSL,
} from '../src/gpu/scene-buffers.mjs';
import {
  PATHTRACE_WGSL,
  PATHTRACE_PROBES_WGSL,
  BoundedPathTracer,
  buildHdriImportanceTable,
  traceRayMisCpu,
} from '../src/gpu/pathtrace.mjs';
import {
  DDGI_TRACE_CASCADE_WGSL,
  DDGI_BLEND_CASCADE_WGSL,
} from '../src/gpu/ddgi-cascade.mjs';

const CAMERA = { eye: [0, 1.5, 5], target: [0, 1.0, 0], fovDeg: 45, near: 0.1, far: 200 };

// Load live Rust Naga 31.0.1 WASM validator when sibling validator package is present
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

function srgbToLinear(c) {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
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

/** Build a vertical quad facing +Z centered at (cx, cy, z) of size (w x h) with UVs in [0, 1]^2. */
function makeVerticalQuad(w = 2, h = 2, cx = 0, cy = 0, z = 0) {
  const hw = w * 0.5;
  const hh = h * 0.5;
  return {
    positions: new Float32Array([
      cx - hw, cy - hh, z,
      cx + hw, cy - hh, z,
      cx + hw, cy + hh, z,
      cx - hw, cy + hh, z,
    ]),
    normals: new Float32Array([
      0, 0, 1,
      0, 0, 1,
      0, 0, 1,
      0, 0, 1,
    ]),
    uvs: new Float32Array([
      0, 1,
      1, 1,
      1, 0,
      0, 0,
    ]),
    indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
  };
}

function assertColorNear(actual, expected, tol, label) {
  assert.ok(actual && actual.length >= 3, `${label}: expected RGB albedo array, got ${JSON.stringify(actual)}`);
  for (let c = 0; c < 3; c++) {
    assert.ok(
      Math.abs(actual[c] - expected[c]) <= tol,
      `${label} channel ${c}: got ${actual[c].toFixed(4)}, expected ${expected[c].toFixed(4)} (tol ${tol})`,
    );
  }
}

// ============================================================================
// 1. Per-vertex colours (Float32 RGB gradient + Uint8 RGBA)
// ============================================================================

test('4.4 vertex colours: ray hits interpolate per-vertex RGB colours via barycentrics', () => {
  const gradQuad = makeVerticalQuad(2, 2, 0, 0, 0);
  // Left edge pure red [1, 0, 0], right edge pure blue [0, 0, 1]
  gradQuad.colors = new Float32Array([
    1.0, 0.0, 0.0,
    0.0, 0.0, 1.0,
    0.0, 0.0, 1.0,
    1.0, 0.0, 0.0,
  ]);

  const u8Quad = makeVerticalQuad(2, 2, 4, 0, 0);
  u8Quad.colors = new Uint8Array([
    26, 230, 51, 255,
    26, 230, 51, 255,
    26, 230, 51, 255,
    26, 230, 51, 255,
  ]);

  const scene = createScene({});
  scene.add('grad', gradQuad, { color: [1, 1, 1], roughness: 0.8 }, { pos: [0, 0, 0] });
  scene.add('u8', u8Quad, { color: [0.5, 1.0, 1.0], roughness: 0.8 }, { pos: [0, 0, 0] });

  const packed = sceneToBuffers(scene);

  // Left side of grad quad (x = -0.8 -> u = 0.1 -> 90% red, 10% blue)
  const hLeft = traceSceneRayCpu(packed, [-0.8, 0, 2], [0, 0, -1]);
  assert.equal(hLeft.hit, true);
  assertColorNear(hLeft.albedo, [0.9, 0.0, 0.1], 0.02, 'vertex-colour left');

  // Center of grad quad (x = 0 -> u = 0.5 -> 50% red, 50% blue)
  const hMid = traceSceneRayCpu(packed, [0.0, 0, 2], [0, 0, -1]);
  assert.equal(hMid.hit, true);
  assertColorNear(hMid.albedo, [0.5, 0.0, 0.5], 0.02, 'vertex-colour midpoint');

  // Right side of grad quad (x = +0.8 -> u = 0.9 -> 10% red, 90% blue)
  const hRight = traceSceneRayCpu(packed, [0.8, 0, 2], [0, 0, -1]);
  assert.equal(hRight.hit, true);
  assertColorNear(hRight.albedo, [0.1, 0.0, 0.9], 0.02, 'vertex-colour right');

  // Uint8 vertex colours multiplied by material base colour [0.5, 1.0, 1.0]
  const hU8 = traceSceneRayCpu(packed, [4.0, 0, 2], [0, 0, -1]);
  assert.equal(hU8.hit, true);
  assertColorNear(hU8.albedo, [(26 / 255) * 0.5, 230 / 255, 51 / 255], 0.02, 'uint8 vertex colour * mat.color');
});

// ============================================================================
// 2. Base-colour textures (baseColorTexture, scene.textures, UV transforms)
// ============================================================================

test('4.4 baseColorTexture: ray hits sample base-colour texture with sRGB->linear and UV scale', () => {
  // 2x2 vivid RGBA texture:
  //   row 0 (v=0..0.5, top):    left = red (255,25,25),   right = gold (255,217,25)
  //   row 1 (v=0.5..1, bottom): left = cyan (25,217,255), right = green (25,230,51)
  const rgba = new Uint8Array([
    255, 25, 25, 255,    255, 217, 25, 255,
    25, 217, 255, 255,   25, 230, 51, 255,
  ]);
  const texDesc = { rgba, width: 2, height: 2 };

  const quad = makeVerticalQuad(2, 2, 0, 0, 0);
  const tiledQuad = makeVerticalQuad(2, 2, 4, 0, 0);

  const scene = createScene({});
  scene.textures = [texDesc];
  scene.add('textured', quad, { color: [1, 1, 1], baseColorTexture: texDesc, roughness: 0.7 }, { pos: [0, 0, 0] });
  scene.add('indexedTex', tiledQuad, { color: [1, 1, 1], baseColorTexture: { index: 0 }, uvScale: [2, 2], roughness: 0.7 }, { pos: [0, 0, 0] });

  const packed = sceneToBuffers(scene);

  // Sample exact texel centers of the 2x2 texture on quad [-1..1]x[-1..1]:
  //   x=-0.5, y=+0.5 -> u=0.25, v=0.25 -> texel (0, 0) = red
  const hTL = traceSceneRayCpu(packed, [-0.5, 0.5, 2], [0, 0, -1]);
  assert.equal(hTL.hit, true);
  assertColorNear(hTL.albedo, [srgbToLinear(1), srgbToLinear(25 / 255), srgbToLinear(25 / 255)], 0.03, 'texel top-left red');

  //   x=+0.5, y=+0.5 -> u=0.75, v=0.25 -> texel (1, 0) = gold
  const hTR = traceSceneRayCpu(packed, [0.5, 0.5, 2], [0, 0, -1]);
  assert.equal(hTR.hit, true);
  assertColorNear(hTR.albedo, [srgbToLinear(1), srgbToLinear(217 / 255), srgbToLinear(25 / 255)], 0.03, 'texel top-right gold');

  //   x=-0.5, y=-0.5 -> u=0.25, v=0.75 -> texel (0, 1) = cyan
  const hBL = traceSceneRayCpu(packed, [-0.5, -0.5, 2], [0, 0, -1]);
  assert.equal(hBL.hit, true);
  assertColorNear(hBL.albedo, [srgbToLinear(25 / 255), srgbToLinear(217 / 255), srgbToLinear(1)], 0.03, 'texel bottom-left cyan');

  //   x=+0.5, y=-0.5 -> u=0.75, v=0.75 -> texel (1, 1) = green
  const hBR = traceSceneRayCpu(packed, [0.5, -0.5, 2], [0, 0, -1]);
  assert.equal(hBR.hit, true);
  assertColorNear(hBR.albedo, [srgbToLinear(25 / 255), srgbToLinear(230 / 255), srgbToLinear(51 / 255)], 0.03, 'texel bottom-right green');

  // Indexed scene.textures + uvScale: [2, 2]: u=0.625 -> tiled u=1.25 -> wraps to 0.25 (left column), v=0.125 -> 0.25 (top row) -> red!
  const hTiled = traceSceneRayCpu(packed, [4.25, 0.75, 2], [0, 0, -1]);
  assert.equal(hTiled.hit, true);
  assertColorNear(hTiled.albedo, [srgbToLinear(1), srgbToLinear(25 / 255), srgbToLinear(25 / 255)], 0.03, 'indexed tex + uvScale repeat');
});

// ============================================================================
// 3. Alpha cutouts (alphaCutoff) — opaque hits, transparent passes through
// ============================================================================

test('4.4 alphaCutoff cutouts: opaque texels block rays while transparent holes pass through (closest-hit & anyHit)', () => {
  // 2x1 cutout grille: left texel opaque warm yellow (a=255), right texel transparent hole (a=0)
  const cutoutTex = {
    rgba: new Uint8Array([
      255, 230, 51, 255,   255, 230, 51, 0,
    ]),
    width: 2,
    height: 1,
  };
  const grille = makeVerticalQuad(2, 2, 0, 0, 0);
  const backWall = makeVerticalQuad(4, 4, 0, 0, -2);

  const scene = createScene({});
  scene.add('grille', grille, {
    color: [1, 1, 1],
    baseColorTexture: cutoutTex,
    alphaCutoff: 0.5,
    doubleSided: true,
    roughness: 0.8,
  }, { pos: [0, 0, 0] });
  scene.add('backWall', backWall, {
    color: [0.1, 0.2, 0.95],
    roughness: 0.8,
  }, { pos: [0, 0, 0] });

  const packed = sceneToBuffers(scene);

  // Ray through opaque left half (x = -0.5, u = 0.25) -> hits grille at z = 0 (t = 2)
  const hOpaque = traceSceneRayCpu(packed, [-0.5, 0, 2], [0, 0, -1]);
  assert.equal(hOpaque.hit, true);
  assert.ok(Math.abs(hOpaque.t - 2.0) < 1e-3, `opaque cutout hit expected t=2.0, got ${hOpaque.t}`);
  assertColorNear(hOpaque.albedo, [srgbToLinear(1), srgbToLinear(230 / 255), srgbToLinear(51 / 255)], 0.03, 'opaque cutout bar albedo');

  // Ray through transparent right half (x = +0.5, u = 0.75) -> passes through grille, hits blue wall at z = -2 (t = 4)!
  const hHole = traceSceneRayCpu(packed, [0.5, 0, 2], [0, 0, -1]);
  assert.equal(hHole.hit, true);
  assert.ok(Math.abs(hHole.t - 4.0) < 1e-3, `transparent cutout hole must pass through to z=-2 (t=4.0), got t=${hHole.t}`);
  assertColorNear(hHole.albedo, [0.1, 0.2, 0.95], 0.02, 'wall behind transparent cutout hole');

  // Shadow ray (anyHit = true) from backWall toward +Z light through transparent hole -> UNOCCLUDED!
  const shHole = traceSceneRayCpu(packed, [0.5, 0, -1.9], [0, 0, 1], 10, true);
  assert.equal(shHole.hit, false, 'anyHit shadow ray through transparent cutout hole must NOT be blocked');

  // Shadow ray (anyHit = true) from backWall toward +Z light through opaque bar -> OCCLUDED!
  const shBar = traceSceneRayCpu(packed, [-0.5, 0, -1.9], [0, 0, 1], 10, true);
  assert.equal(shBar.hit, true, 'anyHit shadow ray through opaque cutout bar must be blocked');
  assert.ok(Math.abs(shBar.t - 1.9) < 1e-3, `shadow ray should hit bar at t=1.9, got ${shBar.t}`);
});

// ============================================================================
// 4. Multi-material groups with shared seam vertices
// ============================================================================

test('4.4 multi-material groups: per-group materials resolve accurately even across shared seam vertices', () => {
  // Two adjacent quads sharing vertices 2 and 3 along x = 0:
  //   Left quad  (indices 0..5):  x in [-2, 0] -> Group 0 (red)
  //   Right quad (indices 6..11): x in [0, +2] -> Group 1 (green)
  const stripMesh = {
    positions: new Float32Array([
      -2, -1, 0,   // 0
       0, -1, 0,   // 1 (shared seam!)
       0,  1, 0,   // 2 (shared seam!)
      -2,  1, 0,   // 3
       2, -1, 0,   // 4
       2,  1, 0,   // 5
    ]),
    normals: new Float32Array([
      0, 0, 1,  0, 0, 1,  0, 0, 1,  0, 0, 1,  0, 0, 1,  0, 0, 1,
    ]),
    uvs: new Float32Array([
      0, 1,  0.5, 1,  0.5, 0,  0, 0,  1, 1,  1, 0,
    ]),
    indices: new Uint32Array([
      0, 1, 2,  0, 2, 3,  // Group 0: x in [-2, 0]
      1, 4, 5,  1, 5, 2,  // Group 1: x in [0, +2] (starts with shared vertex 1!)
    ]),
  };

  const scene = createScene({});
  scene.objects.push({
    id: 'multiMatStrip',
    mesh: stripMesh,
    material: [
      { color: [0.92, 0.12, 0.10], roughness: 0.7 },
      { color: [0.10, 0.88, 0.18], roughness: 0.4 },
    ],
    groups: [
      { start: 0, count: 6, materialIndex: 0 },
      { start: 6, count: 6, materialIndex: 1 },
    ],
    transform: { pos: [0, 0, 0] },
  });

  const packed = sceneToBuffers(scene);

  const hRed = traceSceneRayCpu(packed, [-1.0, 0, 2], [0, 0, -1]);
  assert.equal(hRed.hit, true);
  assertColorNear(hRed.albedo, [0.92, 0.12, 0.10], 0.02, 'group 0 red albedo');

  const hGreen = traceSceneRayCpu(packed, [1.0, 0, 2], [0, 0, -1]);
  assert.equal(hGreen.hit, true);
  assertColorNear(hGreen.albedo, [0.10, 0.88, 0.18], 0.02, 'group 1 green albedo');
  assert.notEqual(hRed.materialId, hGreen.materialId, 'group 0 and group 1 must resolve distinct materialIds');
});

// ============================================================================
// 5. Scattered layers as shared instanced shapes + compact word[7] RGB555/seed tints
// ============================================================================

test('4.4 scatterLayers: packed as shared instanced BLAS shapes with exact transforms and RGB555 tints', () => {
  const cube = geom.bevelBox(1, 1, 1, 0.02, 1);
  const cubeTris = cube.indices.length / 3;

  const records = packCompactScatter([
    { pos: [-4, 0, 0], scale: 1.0, rot: [0, 0, 0], tint: [1.0, 0.1, 0.1] },
    { pos: [ 0, 0, 0], scale: 1.0, rot: [0, Math.PI * 0.25, 0], tint: [0.1, 1.0, 0.1] },
    { pos: [ 4, 0, 0], scale: 1.5, rot: [0, 0, 0], tint: [0.1, 0.2, 1.0] },
    { pos: [ 8, 0, 0], scale: 1.0, rot: [0, 0, 0], seed: 0.5 }, // legacy un-tinted seed variation
  ]);

  const scene = createScene({});
  scene.scatterLayers = [{
    id: 'tintedCubes',
    mesh: cube,
    material: { color: [0.8, 0.8, 0.8], roughness: 0.7 },
    records,
  }];

  const packed = sceneToBuffers(scene);

  // Must reuse ONE shared BLAS (zero triangle duplication!) across all 4 scatter instances
  assert.equal(packed.blasList.length, 1, `expected 1 shared BLAS for scatter layer, got ${packed.blasList.length}`);
  assert.equal(packed.triangleCount, cubeTris, `expected shared triangleCount=${cubeTris}, got ${packed.triangleCount}`);
  assert.equal(packed.instanceCount, 4, `expected 4 TLAS instances from scatter layer, got ${packed.instanceCount}`);

  const quantRgb555Lin = (r, g, b) => [
    srgbToLinear(Math.round(r * 31) / 31),
    srgbToLinear(Math.round(g * 31) / 31),
    srgbToLinear(Math.round(b * 31) / 31),
  ];

  // Instance 0: crimson tint
  const h0 = traceSceneRayCpu(packed, [-4, 0, 3], [0, 0, -1]);
  assert.equal(h0.hit, true, 'ray must hit scatter instance 0');
  const exp0 = quantRgb555Lin(1.0, 0.1, 0.1).map((c) => c * 0.8);
  assertColorNear(h0.albedo, exp0, 0.02, 'scatter instance 0 crimson tint');

  // Instance 1: rotated emerald tint
  const h1 = traceSceneRayCpu(packed, [0, 0, 3], [0, 0, -1]);
  assert.equal(h1.hit, true, 'ray must hit rotated scatter instance 1');
  const exp1 = quantRgb555Lin(0.1, 1.0, 0.1).map((c) => c * 0.8);
  assertColorNear(h1.albedo, exp1, 0.02, 'scatter instance 1 emerald tint');

  // Instance 2: scaled 1.5x cobalt tint (front face at z = +0.75 -> t = 2.25 from z = 3)
  const h2 = traceSceneRayCpu(packed, [4, 0, 3], [0, 0, -1]);
  assert.equal(h2.hit, true, 'ray must hit scaled scatter instance 2');
  assert.ok(Math.abs(h2.t - 2.25) < 0.05, `scaled 1.5x cube front face expected t≈2.25, got ${h2.t}`);
  const exp2 = quantRgb555Lin(0.1, 0.2, 1.0).map((c) => c * 0.8);
  assertColorNear(h2.albedo, exp2, 0.02, 'scatter instance 2 cobalt tint');

  // Instance 3: un-tinted seed = 0.5 -> mix([0.86,0.92,0.84], [1.12,1.06,0.94], 0.5) * 0.8
  const h3 = traceSceneRayCpu(packed, [8, 0, 3], [0, 0, -1]);
  assert.equal(h3.hit, true, 'ray must hit un-tinted scatter instance 3');
  assertColorNear(h3.albedo, [0.99 * 0.8, 0.99 * 0.8, 0.89 * 0.8], 0.02, 'scatter instance 3 seed variation tint');
});

// ============================================================================
// 6. Code-made defineMaterial() (fieldGraph) procedural colours & cutout opacity
// ============================================================================

test('4.4 defineMaterial(): procedural fieldGraph colours and world-space variation bake into ray scene', () => {
  const uvGradMat = defineMaterial(({ uv, vec3, mix, smoothstep }) => ({
    color: mix(vec3(0.95, 0.10, 0.08), vec3(0.08, 0.20, 0.95), smoothstep(0.15, 0.85, uv.x)),
    roughness: 0.65,
  }), { name: 'uv_grad' });

  const worldPosMat = defineMaterial(({ pos, vec3, mix, step }) => ({
    color: mix(vec3(0.90, 0.80, 0.10), vec3(0.10, 0.85, 0.40), step(0.0, pos.x)),
    roughness: 0.7,
  }), { name: 'world_split' });

  const procCutoutMat = defineMaterial(({ uv, vec3, step }) => ({
    color: vec3(0.85, 0.15, 0.75),
    opacity: step(uv.x, 0.5),
    roughness: 0.6,
  }), { name: 'proc_cutout', alphaCutoff: 0.5, doubleSided: true });

  const plane = geom.plane(4, 4, 8, 8);
  const quad = makeVerticalQuad(2, 2, 0, 0, 0);
  // Subdivided vertical quad so procedural opacity transitions cleanly between left & right halves
  const cutoutCard = {
    positions: new Float32Array([
      -1, -1, 0,   0, -1, 0,   0,  1, 0,  -1,  1, 0,   // left opaque half (u=0..0.4)
       0, -1, 0,   1, -1, 0,   1,  1, 0,   0,  1, 0,   // right transparent half (u=0.6..1.0)
    ]),
    normals: new Float32Array([
      0, 0, 1,  0, 0, 1,  0, 0, 1,  0, 0, 1,
      0, 0, 1,  0, 0, 1,  0, 0, 1,  0, 0, 1,
    ]),
    uvs: new Float32Array([
      0.0, 1,  0.4, 1,  0.4, 0,  0.0, 0,
      0.6, 1,  1.0, 1,  1.0, 0,  0.6, 0,
    ]),
    indices: new Uint32Array([0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]),
  };

  const scene = createScene({});
  // Horizontal plane at y = 0: x in [-2, +2] maps to uv.x in [0, 1]
  scene.add('procPlane', plane, uvGradMat, { pos: [0, 0, 0] });
  // Same quad mesh placed at x = -4 (pos.x < 0 -> gold) and x = +4 (pos.x > 0 -> green)
  scene.add('worldGold', quad, worldPosMat, { pos: [-4, 2, 0] });
  scene.add('worldGreen', quad, worldPosMat, { pos: [4, 2, 0] });
  // Procedural cutout card at z = 0 in front of a teal backdrop at z = -2 (offset to x = 8)
  scene.add('procCutout', cutoutCard, procCutoutMat, { pos: [8, 2, 0] });
  scene.add('procBackdrop', makeVerticalQuad(4, 4, 8, 2, -2), { color: [0.10, 0.75, 0.85], roughness: 0.7 }, { pos: [0, 0, 0] });

  const packed = sceneToBuffers(scene);

  // Left side of procedural plane (u ≈ 0.05 -> red)
  const hLeft = traceSceneRayCpu(packed, [-1.8, 2, 0], [0, -1, 0]);
  assert.equal(hLeft.hit, true);
  assertColorNear(hLeft.albedo, [0.95, 0.10, 0.08], 0.05, 'defineMaterial UV left red');

  // Right side of procedural plane (u ≈ 0.95 -> blue)
  const hRight = traceSceneRayCpu(packed, [1.8, 2, 0], [0, -1, 0]);
  assert.equal(hRight.hit, true);
  assertColorNear(hRight.albedo, [0.08, 0.20, 0.95], 0.05, 'defineMaterial UV right blue');

  // World-space defineMaterial on two instances sharing the same mesh
  const hGold = traceSceneRayCpu(packed, [-4, 2, 2], [0, 0, -1]);
  assert.equal(hGold.hit, true);
  assertColorNear(hGold.albedo, [0.90, 0.80, 0.10], 0.03, 'defineMaterial world pos < 0 gold');

  const hGreen = traceSceneRayCpu(packed, [4, 2, 2], [0, 0, -1]);
  assert.equal(hGreen.hit, true);
  assertColorNear(hGreen.albedo, [0.10, 0.85, 0.40], 0.03, 'defineMaterial world pos > 0 green');

  // Procedural defineMaterial cutout: left opaque magenta blocks at t=2, right transparent hole passes to teal backdrop at t=4
  const hCutOpaque = traceSceneRayCpu(packed, [7.5, 2, 2], [0, 0, -1]);
  assert.equal(hCutOpaque.hit, true);
  assert.ok(Math.abs(hCutOpaque.t - 2.0) < 1e-3, `procedural cutout opaque half expected t=2, got ${hCutOpaque.t}`);
  assertColorNear(hCutOpaque.albedo, [0.85, 0.15, 0.75], 0.03, 'defineMaterial cutout opaque magenta');

  const hCutHole = traceSceneRayCpu(packed, [8.5, 2, 2], [0, 0, -1]);
  assert.equal(hCutHole.hit, true);
  assert.ok(Math.abs(hCutHole.t - 4.0) < 1e-3, `procedural cutout transparent half expected t=4, got ${hCutHole.t}`);
  assertColorNear(hCutHole.albedo, [0.10, 0.75, 0.85], 0.03, 'defineMaterial cutout hole backdrop teal');

  // CPU MIS path tracer must also receive parity albedo (vivid red hit -> R >> B under uniform white sky)
  const whiteSky = buildHdriImportanceTable(new Float32Array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]), 2, 2);
  let sumR = 0, sumB = 0;
  for (let s = 0; s < 16; s++) {
    const res = traceRayMisCpu(packed, whiteSky, [-1.8, 2, 0], [0, -1, 0], { maxBounces: 2, seed: 100 + s });
    sumR += res.radiance[0];
    sumB += res.radiance[2];
  }
  assert.ok(sumR > sumB * 4.0 && sumR > 0.5, `traceRayMisCpu on red defineMaterial surface should produce red-dominant radiance (R=${sumR.toFixed(3)}, B=${sumB.toFixed(3)})`);
});

// ============================================================================
// 7. Compute Slot Tables, WebGPU 1.0 Limits, Naga 31.0.1 & Live Renderer DDGI/PT Wiring
// ============================================================================

test('4.4 WebGPU 1.0 compute slot tables + live Rust Naga 31.0.1 validation + DDGI & PathTracer wiring', async (t) => {
  // 1. Verify strict WebGPU 1.0 guaranteed baseline limits across all ray-scene compute shaders
  const shaders = [
    ['DDGI_TRACE_CASCADE_WGSL', DDGI_TRACE_CASCADE_WGSL, { maxStorage: 8, maxSampled: 16, maxUniform: 12, maxStorageTex: 4 }],
    ['DDGI_BLEND_CASCADE_WGSL', DDGI_BLEND_CASCADE_WGSL, { maxStorage: 8, maxSampled: 16, maxUniform: 12, maxStorageTex: 4 }],
    ['PATHTRACE_WGSL', PATHTRACE_WGSL, { maxStorage: 8, maxSampled: 16, maxUniform: 12, maxStorageTex: 4 }],
    ['PATHTRACE_PROBES_WGSL', PATHTRACE_PROBES_WGSL, { maxStorage: 8, maxSampled: 16, maxUniform: 12, maxStorageTex: 4 }],
    ['LBVH_MORTON_WGSL', LBVH_MORTON_WGSL, { maxStorage: 8, maxSampled: 16, maxUniform: 12, maxStorageTex: 4 }],
    ['LBVH_RADIX_WGSL', LBVH_RADIX_WGSL, { maxStorage: 8, maxSampled: 16, maxUniform: 12, maxStorageTex: 4 }],
    ['LBVH_BUILD_WGSL', LBVH_BUILD_WGSL, { maxStorage: 8, maxSampled: 16, maxUniform: 12, maxStorageTex: 4 }],
    ['LBVH_REFIT_WGSL', LBVH_REFIT_WGSL, { maxStorage: 8, maxSampled: 16, maxUniform: 12, maxStorageTex: 4 }],
  ];

  for (const [name, wgsl, lim] of shaders) {
    const c = countWgslBindings(wgsl);
    assert.ok(c.storageBufs <= lim.maxStorage, `${name}: storage buffers ${c.storageBufs} > ${lim.maxStorage}`);
    assert.ok(c.sampledTex <= lim.maxSampled, `${name}: sampled textures ${c.sampledTex} > ${lim.maxSampled}`);
    assert.ok(c.uniformBufs <= lim.maxUniform, `${name}: uniform buffers ${c.uniformBufs} > ${lim.maxUniform}`);
    assert.ok(c.storageTex <= lim.maxStorageTex, `${name}: storage textures ${c.storageTex} > ${lim.maxStorageTex}`);
    assert.ok(c.samplers <= 16, `${name}: samplers ${c.samplers} > 16`);
  }

  // Verify exported RAY_SCENE_SLOT_TABLES match live WGSL declarations 1:1
  for (const [key, wgsl] of [
    ['ddgiTrace', DDGI_TRACE_CASCADE_WGSL],
    ['pathTraceSlice', PATHTRACE_WGSL],
    ['pathTraceProbes', PATHTRACE_PROBES_WGSL],
  ]) {
    const expected = RAY_SCENE_SLOT_TABLES[key];
    const actual = countWgslBindings(wgsl);
    assert.equal(actual.storageBufs, expected.storageBufs, `RAY_SCENE_SLOT_TABLES.${key}.storageBufs mismatch`);
    assert.equal(actual.sampledTex, expected.sampledTex, `RAY_SCENE_SLOT_TABLES.${key}.sampledTex mismatch`);
    assert.equal(actual.uniformBufs, expected.uniformBufs, `RAY_SCENE_SLOT_TABLES.${key}.uniformBufs mismatch`);
    assert.equal(actual.storageTex, expected.storageTex, `RAY_SCENE_SLOT_TABLES.${key}.storageTex mismatch`);
    assert.equal(actual.samplers, expected.samplers, `RAY_SCENE_SLOT_TABLES.${key}.samplers mismatch`);
  }

  // Verify ray-scene shaders declare scene albedo texture arrays & perform alpha-cutout rejection
  for (const [name, wgsl] of [
    ['DDGI_TRACE_CASCADE_WGSL', DDGI_TRACE_CASCADE_WGSL],
    ['PATHTRACE_WGSL', PATHTRACE_WGSL],
    ['PATHTRACE_PROBES_WGSL', PATHTRACE_PROBES_WGSL],
  ]) {
    assert.match(wgsl, /\bsceneAlbedoTex\s*:\s*texture_2d_array<f32>/, `${name} must declare sceneAlbedoTex`);
    assert.match(wgsl, /\bsceneExtAlbedoTex\s*:\s*texture_2d_array<f32>/, `${name} must declare sceneExtAlbedoTex`);
    assert.match(wgsl, /\bsceneTexSampler\s*:\s*sampler\b/, `${name} must declare sceneTexSampler`);
  }
  assert.match(CWBVH_TRAVERSE_WGSL, /textureSampleLevel\s*\(\s*scene(?:Ext)?AlbedoTex\s*,\s*sceneTexSampler/, 'CWBVH traversal must sample scene albedo textures at explicit LOD 0.0');

  // 2. Live Rust Naga 31.0.1 validation
  if (validateWgslSync) {
    for (const [name, wgsl] of shaders) {
      const res = validateWgslSync(wgsl);
      assert.equal(res.ok, true, `Naga 31.0.1 rejected ${name}: ${JSON.stringify(res.errors ?? res.error ?? res)}`);
    }
  }

  // 3. End-to-end renderer DDGI + PathTracer wiring on strict fake-gpu with all 5 features
  install();
  log.errors.length = 0;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  const dev = r.device;

  const ddgiSysBgs = [];
  const origCreateBg = dev.createBindGroup.bind(dev);
  dev.createBindGroup = (desc) => {
    const bg = origCreateBg(desc);
    if (desc?.label === 'ddgi-trace-sys-bg') ddgiSysBgs.push(desc);
    return bg;
  };

  const warns = [];
  const origWarn = console.warn;
  console.warn = (...a) => { warns.push(a.join(' ')); };

  try {
    const sc = createScene({ preset: 'outdoor', sunIntensity: 3.0, cloudCoverage: 0, bloomStrength: 0 });
    const tex = { rgba: new Uint8Array([255, 30, 30, 255, 255, 220, 30, 0]), width: 2, height: 1 };
    const vQuad = makeVerticalQuad(2, 2, -2, 1, 0);
    vQuad.colors = new Float32Array([0.1, 0.9, 0.2, 0.1, 0.9, 0.2, 0.1, 0.9, 0.2, 0.1, 0.9, 0.2]);
    const procMat = defineMaterial(({ uv, vec3, mix }) => ({
      color: mix(vec3(0.9, 0.1, 0.1), vec3(0.1, 0.1, 0.9), uv.x),
      roughness: 0.7,
    }));

    sc.add('vcolPanel', vQuad, { color: [1, 1, 1], roughness: 0.8 }, { pos: [0, 0, 0] });
    sc.add('cutoutGrille', makeVerticalQuad(2, 2, 0, 1, 0), {
      color: [1, 1, 1], baseColorTexture: tex, alphaCutoff: 0.5, doubleSided: true, wrapS: 'clamp', wrapT: 'mirror', roughness: 0.8,
    }, { pos: [0, 0, 0] });
    sc.add('procCard', makeVerticalQuad(2, 2, 2, 1, 0), procMat, { pos: [0, 0, 0] });

    // Multi-material object
    const strip = {
      positions: new Float32Array([-1, 0, -2, 0, 0, -2, 0, 2, -2, -1, 2, -2, 1, 0, -2, 1, 2, -2]),
      normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]),
      uvs: new Float32Array([0, 1, 0.5, 1, 0.5, 0, 0, 0, 1, 1, 1, 0]),
      indices: new Uint32Array([0, 1, 2, 0, 2, 3, 1, 4, 5, 1, 5, 2]),
    };
    sc.objects.push({
      id: 'multiWall',
      mesh: strip,
      material: [{ color: [0.9, 0.1, 0.1] }, { color: [0.1, 0.8, 0.2] }],
      groups: [{ start: 0, count: 6, materialIndex: 0 }, { start: 6, count: 6, materialIndex: 1 }],
      transform: { pos: [0, 0, 0] },
    });

    // Scatter layer with 3 tinted cubes
    const scatterCube = geom.bevelBox(0.5, 0.5, 0.5, 0.01, 1);
    sc.scatterLayers = [{
      id: 'scatteredTufts',
      mesh: scatterCube,
      material: { color: [0.9, 0.9, 0.9], roughness: 0.8 },
      records: packCompactScatter([
        { pos: [-1, 0.25, 1], scale: 1, tint: [1, 0.2, 0.1] },
        { pos: [ 0, 0.25, 1], scale: 1, tint: [0.2, 1, 0.2] },
        { pos: [ 1, 0.25, 1], scale: 1, tint: [0.1, 0.3, 1] },
      ]),
    }];

    await r.setScene(sc);
    await r.setGI('ddgi');
    await r.whenTexturesReady();

    assert.equal(r.render(CAMERA, 0, { force: true }), true);
    assert.deepEqual(log.errors, [], `unexpected fake-gpu errors during DDGI render: ${log.errors.join('; ')}`);

    // DDGI BVH must include the 3 regular meshes + 2 multi-material groups + 3 scatter instances = 8 instances
    const bvh = r._worldPasses._ddgiBvh;
    assert.ok(bvh, 'DDGI CWBVH must be built');
    assert.equal(bvh.instanceCount, 8, `expected 8 DDGI TLAS instances (3 objects + 2 groups + 3 scatter), got ${bvh.instanceCount}`);

    // ddgi-trace-sys-bg must bind sceneAlbedoTex (@binding 13), sceneExtAlbedoTex (@binding 14), sceneTexSampler (@binding 15)
    assert.ok(ddgiSysBgs.length > 0, 'DDGI trace bind group must be created');
    const bgDesc = ddgiSysBgs[ddgiSysBgs.length - 1];
    assert.ok(bgDesc.entries.find((e) => e.binding === 13), 'ddgi-trace-sys-bg missing binding 13 (sceneAlbedoTex)');
    assert.ok(bgDesc.entries.find((e) => e.binding === 14), 'ddgi-trace-sys-bg missing binding 14 (sceneExtAlbedoTex)');
    assert.ok(bgDesc.entries.find((e) => e.binding === 15), 'ddgi-trace-sys-bg missing binding 15 (sceneTexSampler)');

    // Standalone BoundedPathTracer with textured packed scene must also render cleanly with 0 errors
    const pt = new BoundedPathTracer(dev, { width: 64, height: 64 });
    const standalonePacked = sceneToBuffers(sc);
    pt.setScene(standalonePacked);
    const enc = dev.createCommandEncoder();
    const sliceRes = pt.renderSlice(enc, CAMERA);
    dev.queue.submit([enc.finish()]);
    assert.ok(sliceRes.dispatchedTiles > 0);
    assert.deepEqual(log.errors, [], `unexpected fake-gpu errors during BoundedPathTracer slice: ${log.errors.join('; ')}`);
    standalonePacked.destroy();
    pt.destroy();
    assert.deepEqual(warns, [], `unexpected console warnings during DDGI/PathTracer parity render: ${warns.join('; ')}`);
  } finally {
    console.warn = origWarn;
    r.dispose();
  }
  assert.equal(memory(dev).bytes, 0, 'all ray-scene, DDGI, and PathTracer GPU resources must be freed on dispose');
});
