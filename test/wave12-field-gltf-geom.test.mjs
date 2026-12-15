// Wave 12 Lane 2 permanent regression tests:
// 1. emit-wgsl analytical height gradient emits `const` identity Jacobian (Firefox/naga process_overrides fix).
// 2. ComputeGraph i32::MIN literal `(-2147483647i - 1i)` and bool uniform/input/output/struct WGSL legality.
// 3. geom.mergeMeshes() preserves matching morph targets (positions, normals, tangents) and warns on mismatches.
// 4. loadGltf()/parseGLB() wires KHR_materials_{sheen,iridescence,anisotropy,volume,clearcoat,specular} + per-slot KHR_texture_transform
//    (including SheenChair untransformed normal/occlusion maps) and explicitly warns on unimplemented extensions.

import test from 'node:test';
import assert from 'node:assert/strict';
import * as F from '../src/field/index.mjs';
import { geom } from '../src/geom/index.mjs';
import { parseGLB, exportGLB } from '../src/gltf/index.mjs';
import { glbBuilder, TRIANGLE, UP, near, warningsOf } from './helpers/glb.mjs';

const PNG_1X1 = Uint8Array.from([
  137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 1, 0, 0, 0, 1, 8, 2, 0, 0, 0,
  144, 119, 83, 222, 0, 0, 0, 12, 73, 68, 65, 84, 8, 215, 99, 248, 207, 192, 0, 0, 3, 1, 1, 0, 24, 221,
  141, 176, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
]);

function withMaterials(materials) {
  const b = glbBuilder();
  const pos = b.floats(TRIANGLE), nrm = b.floats(UP);
  const uv0 = b.floats([0, 0, 1, 0, 0, 1], 'VEC2');
  const uv1 = b.floats([0, 0, 0.5, 0, 0, 0.5], 'VEC2');
  const v0 = b.view(PNG_1X1), v1 = b.view(PNG_1X1);
  return b.finish({
    images: [
      { bufferView: v0, mimeType: 'image/png' },
      { bufferView: v1, mimeType: 'image/png' },
    ],
    textures: [{ source: 0 }, { source: 1 }],
    materials,
    meshes: materials.map((_, i) => ({
      primitives: [{ attributes: { POSITION: pos, NORMAL: nrm, TEXCOORD_0: uv0, TEXCOORD_1: uv1 }, material: i }],
    })),
    nodes: materials.map((_, i) => ({ mesh: i })),
    scenes: [{ nodes: materials.map((_, i) => i) }],
    scene: 0,
  });
}

test('emit-wgsl: analytical height gradient uses flat per-component vec3<f32> derivatives (no mat*x3 compose/index for naga process_overrides safety)', () => {
  const mat = F.defineMaterial('wave12_ad_flat', (ctx) => {
    const p2 = ctx.pos.mul(2.0);
    const xz = ctx.pos.xz;
    return {
      color: F.vec3(0.6, 0.5, 0.4),
      roughness: 0.4,
      metallic: 0.1,
      height: F.fbm(p2, { octaves: 4 }).mul(0.3)
        .add(F.sin(p2.x.mul(3.0).add(F.cos(p2.z.mul(2.5)))).mul(0.1))
        .add(F.fbm(xz.mul(2.0), { octaves: 3 }).mul(0.2))
        .add(F.ridged(xz.mul(1.5), { octaves: 3 }).mul(0.15)),
    };
  });
  const wgsl = mat.fieldGraph.wgsl;
  assert.ok(mat.fieldGraph.hasAnalyticalHeightGrad, 'expected analytical height gradient');
  const gradFnStart = wgsl.indexOf('fn g4_eval_material_height_grad');
  assert.ok(gradFnStart >= 0, 'height_grad function missing');
  const gradFn = wgsl.slice(gradFnStart, wgsl.indexOf('\n}', gradFnStart) + 2);
  assert.doesNotMatch(
    gradFn,
    /\bmat[234]x3<f32>/,
    'height_grad must not pack Jacobians into mat*x3<f32> (triggers naga process_overrides ExpressionAlreadyInScope on indexed Compose)',
  );
  assert.doesNotMatch(
    gradFn,
    /\bad\d+\[\d+\]/,
    'height_grad must not index derivative matrices with [k]',
  );
  assert.match(gradFn, /\blet ad\d+_0: vec3<f32> = vec3<f32>\(1\.0, 0\.0, 0\.0\);/);
});

test('ComputeGraph: i32::MIN uses (-2147483647i - 1i) across reduce, prefixSum, and map consts (zero -2147483648i)', () => {
  const cg = F.defineComputeGraph((g) => {
    const c = g.input('c', 'i32');
    g.output('redMax', c.reduce('max'));
    g.output('scanMax', c.prefixSum({ op: 'max', exclusive: true }));
    g.output('clamped', c.map((x, h) => x.max(h.i32(-2147483648))));
  });
  for (const pass of cg.compiled.passes) {
    assert.doesNotMatch(pass.wgsl, /-2147483648i/, `${pass.id} must not emit unrepresentable -2147483648i literal`);
    assert.match(pass.wgsl, /\(-2147483647i - 1i\)/, `${pass.id} should spell i32::MIN as (-2147483647i - 1i)`);
  }
  const out = cg.createRunner().runCpu({ c: Int32Array.from([-50, -2147483648, 42, -7]) });
  assert.equal(out.redMax[0], 42);
  assert.deepEqual(Array.from(out.scanMax), [-2147483648, -50, -50, 42]);
  assert.deepEqual(Array.from(out.clamped), [-50, -2147483648, 42, -7]);
});

test('ComputeGraph: bool uniforms, bool inputs, fused bool locals, and bool outputs emit valid WGSL u32<->bool conversions', () => {
  const cg = F.defineComputeGraph((g) => {
    const a = g.input('a', 'f32');
    const mask = g.input('mask', 'bool');
    const flip = g.uniform('flip', 'bool', true);
    const scaled = g.map([a, mask], ([x, m], h) => h.select(flip, h.select(m, x.mul(2.0), x), x.neg()));
    const isPos = scaled.map((x) => x.gt(0.0));
    g.output('scaled', scaled);
    g.output('isPos', isPos);
  });
  const scaledPass = cg.compiled.passes.find((p) => p.outputId === cg.compiled.outputs.scaled);
  const posPass = cg.compiled.passes.find((p) => p.outputId === cg.compiled.outputs.isPos);
  assert.match(scaledPass.wgsl, /\(uParams\.u_flip != 0u\)/, 'bool uniform read must convert u32 -> bool');
  assert.match(scaledPass.wgsl, /\(in_1\[idx\] != 0u\)/, 'bool storage input read must convert u32 -> bool');
  assert.match(posPass.wgsl, /outBuf\[idx\] = select\(0u, 1u,/, 'bool storage output write must convert bool -> u32');

  // Verify fused map with intermediate bool local uses `let fused_0: bool` (not u32)
  const cgFused = F.defineComputeGraph((g) => {
    const a = g.input('a', 'f32');
    const cond = a.map((x) => x.gt(0.0));
    const res = cond.map((b, h) => h.select(b, h.f32(1.0), h.f32(-1.0)));
    g.output('res', res);
  });
  assert.match(cgFused.compiled.passes[0].wgsl, /let fused_0: bool =/, 'fused intermediate bool local must have type bool');
});

test('geom.mergeMeshes preserves matching morph targets (positions, normals, tangents) and warns on mismatches', () => {
  const a = geom.bevelBox(1, 1, 1, 0.1);
  const b = geom.sphere(0.5, 6, 4);
  const makeTarget = (mesh, name, dx, dy) => ({
    name,
    positions: Float32Array.from({ length: mesh.vertexCount * 3 }, (_, i) => (i % 3 === 0 ? dx : dy)),
    normals: Float32Array.from({ length: mesh.vertexCount * 3 }, (_, i) => (i % 3 === 1 ? 0.25 : 0)),
    tangents: Float32Array.from({ length: mesh.vertexCount * 3 }, (_, i) => (i % 3 === 2 ? -0.5 : 0)),
  });
  const ma = { ...a, morphTargets: [makeTarget(a, 'flare', 0.2, 0.1), makeTarget(a, 'pulse', 0.4, 0.0)] };
  const mb = { ...b, morphTargets: [makeTarget(b, 'flare', -0.3, 0.5), makeTarget(b, 'pulse', 0.8, 0.1)] };

  let merged;
  const warns = warningsOf(() => { merged = geom.mergeMeshes([ma, mb]); });
  assert.deepEqual(warns, []);
  assert.equal(merged.vertexCount, a.vertexCount + b.vertexCount);
  assert.equal(merged.morphTargets.length, 2);
  assert.equal(merged.morphTargets[0].name, 'flare');
  assert.equal(merged.morphTargets[1].name, 'pulse');
  assert.equal(merged.morphTargets[0].positions.length, merged.vertexCount * 3);
  assert.equal(merged.morphTargets[0].normals.length, merged.vertexCount * 3);
  assert.equal(merged.morphTargets[0].tangents.length, merged.vertexCount * 3);
  near(merged.morphTargets[0].positions.subarray(0, 3), [0.2, 0.1, 0.1]);
  near(merged.morphTargets[0].positions.subarray(a.vertexCount * 3, a.vertexCount * 3 + 3), [-0.3, 0.5, 0.5]);
  near(merged.morphTargets[1].positions.subarray(a.vertexCount * 3, a.vertexCount * 3 + 3), [0.8, 0.1, 0.1]);

  // Mismatched target names warn and drop morphTargets
  const mbRenamed = { ...b, morphTargets: [makeTarget(b, 'other', 0.1, 0.1), makeTarget(b, 'pulse', 0.2, 0.2)] };
  let dropped;
  const misWarns = warningsOf(() => { dropped = geom.mergeMeshes([ma, mbRenamed]); });
  assert.equal(dropped.morphTargets, undefined);
  assert.match(misWarns.join('\n'), /mismatched morph targets/);
});

test('glTF import wires KHR sheen, iridescence, anisotropyTexture, thicknessTexture, clearcoatNormalTexture & per-slot UV transforms', () => {
  const glb = withMaterials([
    {
      name: 'sheen_chair_like',
      pbrMetallicRoughness: {
        baseColorTexture: { index: 0, extensions: { KHR_texture_transform: { scale: [7, 7], offset: [0.1, 0.2], rotation: 0.25 } } },
        metallicRoughnessTexture: { index: 1 },
      },
      normalTexture: { index: 1, scale: 0.8 },
      occlusionTexture: { index: 1, strength: 0.9 },
      extensions: {
        KHR_materials_sheen: {
          sheenColorFactor: [0.9, 0.6, 0.5],
          sheenRoughnessFactor: 0.45,
          sheenColorTexture: { index: 0, extensions: { KHR_texture_transform: { scale: [4, 4] } } },
          sheenRoughnessTexture: { index: 1 },
        },
        KHR_materials_iridescence: {
          iridescenceFactor: 0.85,
          iridescenceIor: 1.38,
          iridescenceThicknessMinimum: 140,
          iridescenceThicknessMaximum: 460,
          iridescenceTexture: { index: 0 },
          iridescenceThicknessTexture: { index: 1, texCoord: 1 },
        },
        KHR_materials_anisotropy: {
          anisotropyStrength: 0.7,
          anisotropyRotation: 0.3,
          anisotropyTexture: { index: 1 },
        },
        KHR_materials_volume: {
          thicknessFactor: 0.6,
          attenuationDistance: 1.5,
          attenuationColor: [0.8, 0.5, 0.2],
          thicknessTexture: { index: 1 },
        },
        KHR_materials_clearcoat: {
          clearcoatFactor: 0.9,
          clearcoatRoughnessFactor: 0.15,
          clearcoatNormalTexture: { index: 0, scale: 0.5 },
        },
        KHR_materials_specular: {
          specularFactor: 0.65,
          specularColorFactor: [0.95, 0.9, 0.85],
        },
      },
    },
    {
      name: 'unsupported_diff_trans',
      extensions: {
        KHR_materials_diffuse_transmission: { diffuseTransmissionFactor: 0.5 },
      },
    },
  ]);

  let asset;
  const warns = warningsOf(() => { asset = parseGLB(glb); });
  assert.equal(warns.length, 1);
  assert.match(warns[0], /KHR_materials_diffuse_transmission/);

  const m = asset.materials[0];
  // Per-slot UV transforms do NOT let baseColor [7,7] clobber untransformed normalTexture/occlusionTexture [1,1]!
  near(m.baseColorTexture.uvScale, [7, 7]);
  near(m.baseColorTexture.uvOffset, [0.1, 0.2]);
  assert.equal(m.baseColorTexture.uvRotation, 0.25);
  near(m.normalTexture.uvScale, [1, 1]);
  near(m.normalTexture.uvOffset, [0, 0]);
  assert.equal(m.normalTexture.uvRotation, 0);
  near(m.occlusionTexture.uvScale, [1, 1]);

  // Direct MaterialDesc KHR extension fields
  near(m.sheenColor, [0.9, 0.6, 0.5]);
  assert.equal(m.sheenRoughness, 0.45);
  near(m.sheenColorTexture.uvScale, [4, 4]);
  assert.equal(m.sheenRoughnessTexture.index, 1);
  assert.equal(m.iridescence, 0.85);
  assert.equal(m.iridescenceIor, 1.38);
  assert.deepEqual(m.iridescenceThicknessRange, [140, 460]);
  assert.equal(m.iridescenceTexture.index, 0);
  assert.equal(m.iridescenceThicknessTexture.texCoord, 1);
  assert.equal(m.anisotropyTexture.index, 1);
  assert.equal(m.thicknessTexture.index, 1);
  assert.equal(m.clearcoatNormalTexture.scale, 0.5);
  assert.equal(m.specularFactor, 0.65);
  near(m.specularColor, [0.95, 0.9, 0.85]);

  // Export -> re-parse round-trip preserves SheenChair-style per-slot transforms
  const back = parseGLB(exportGLB(asset)).materials[0];
  near(back.baseColorTexture.uvScale, [7, 7]);
  near(back.normalTexture.uvScale, [1, 1]);
  near(back.sheenColor, [0.9, 0.6, 0.5]);
  assert.equal(back.iridescence, 0.85);
});
