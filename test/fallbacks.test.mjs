// The shared shader text and the two backends that stand in for WebGPU: WebGL 2 and software.
import test from 'node:test';
import assert from 'node:assert/strict';
import { COMMON_WGSL, PBR_MESH_WGSL, SHADOW_SCATTER_RANGE_WGSL, SSAO_GEN_WGSL, PBR_SHADING_INCLUDE_WGSL, buildCustomFieldPbrWgsl } from '../src/gpu/shaders.mjs';
import { BUILTIN_TEXTURES, resolveTextureLayer, compileField } from '../src/index.mjs';
import { MATERIAL_TEXTURE_LAYERS } from '../src/gpu/index.mjs';

/** Run `fn` and return its result with every console warning it printed. */
function warnings(fn) {
  const list = [], real = console.warn;
  console.warn = (...a) => list.push(a.join(' '));
  try { return { result: fn(), list }; } finally { console.warn = real; }
}

test('shader: a surface seen from close up, or scaled down to millimetres, keeps its own normal', () => {
  const smallest = Number(COMMON_WGSL.match(/fn safeNormalize\([^}]*d>([0-9.e-]+)\)/)[1]);
  const step = 2 * Math.tan(25 * Math.PI / 180) * 0.1 / 1080; // metres between two pixels, 10 cm away on a 1080p screen
  assert.ok((step * step) ** 2 > smallest, 'ambient occlusion rebuilds the normal from two pixel steps');
  assert.ok((0.001 * 0.001) ** 2 > smallest, 'xNrm scales a normal by the product of two axis scales');
  assert.ok((step * step) ** 2 > Number(PBR_SHADING_INCLUDE_WGSL.match(/fn cotF\([^}]*,([0-9.e-]+)\)\);return/)[1]), 'tangents for normal maps');
});

test('shader: contact shading starts at the surface itself, with no fixed offset', () => {
  assert.match(SSAO_GEN_WGSL, /let h=max\(sh,0\.0\)/);
  assert.doesNotMatch(SSAO_GEN_WGSL, /\bsh-0/);
});

test('shader: no built-in moss or shoreline, and no texture named after one building', () => {
  assert.doesNotMatch(PBR_MESH_WGSL, /anisoParams\.[zw]/);
  assert.equal(Object.hasOwn(MATERIAL_TEXTURE_LAYERS, 'lighthouse'), false);
});

test('shader: the shadow of scattered instances can stop where the instances stop', () => {
  assert.match(SHADOW_SCATTER_RANGE_WGSL, /@binding\(1\)var<uniform>u_cull:CU/);
  assert.match(SHADOW_SCATTER_RANGE_WGSL, /if\(u_cull\.cam\.w>0\.0&&distance\(/);
});

test('shader: emissiveIntensity also scales the glow of a field material', () => {
  const c = compileField((f) => ({ color: [1, 1, 1], emissive: [1, 0, 0] }));
  assert.match(buildCustomFieldPbrWgsl(c.wgsl, 'mesh', { uniforms: c.uniforms, ast: c.ast }), /max\(fo\.emissive,vec3f\(0\.0\)\)\*mt\.emissiveStrength\.w/);
});

test('textures: one table gives the layer, the names and the average look', () => {
  BUILTIN_TEXTURES.forEach((t, layer) => {
    for (const name of t.names) {
      assert.equal(resolveTextureLayer(name), layer);
      assert.equal(resolveTextureLayer(name.toUpperCase()), layer);
      assert.equal(MATERIAL_TEXTURE_LAYERS[name], layer);
    }
  });
  assert.equal(resolveTextureLayer('mine', new Map([['mine', 12]])), 12);
  for (const none of [null, '', 'none', 'solid']) assert.equal(resolveTextureLayer(none), -1);
  const { result, list } = warnings(() => resolveTextureLayer('bassalt'));
  assert.equal(result, -1);
  assert.match(list.join(), /Unknown texture "bassalt".*Did you mean "basalt"/);
});
