// Phase 4A Verification: Stylized Toon/Cel Shading & Stabilized Unjittered Display-Res r32uint JFA Outlines
import test from 'node:test';
import assert from 'node:assert/strict';
import { install, makeDevice, memory, log } from './helpers/fake-gpu.mjs';
import {
  STYLE_PRESETS,
  resolveStyleConfig,
  packStyleUniforms,
  evalCelRampCpu,
  evalSdfFaceShadowCpu,
  JFA_EMPTY,
  packJfaCoord,
  unpackJfaCoord,
  computeJfaSteps,
  TOON_SHADING_WGSL,
  JFA_SEED_WGSL,
  JFA_STEP_WGSL,
  JFA_OUTLINE_WGSL,
  StylizedOutlinePass,
} from '../src/gpu/style-toon.mjs';

install();

const WGSL_RESERVED = new Set([
  'meta', 'active', 'filter', 'sample', 'target', 'ref', 'in', 'out', 'mod', 'layout', 'set',
  'abstract', 'alignas', 'alignof', 'as', 'asm', 'async', 'attribute', 'auto', 'await',
  'cast', 'catch', 'class', 'coherent', 'common', 'compile', 'concept', 'crate', 'debugger',
  'delete', 'do', 'enum', 'explicit', 'export', 'extends', 'extern', 'external', 'final',
  'finally', 'friend', 'from', 'get', 'goto', 'groupshared', 'highp', 'impl', 'implements',
  'import', 'inline', 'instanceof', 'interface', 'lowp', 'macro', 'match', 'mediump',
  'module', 'move', 'mut', 'mutable', 'namespace', 'new', 'nil', 'null', 'nullptr', 'of',
  'operator', 'package', 'partition', 'pass', 'patch', 'precise', 'precision', 'priv',
  'protected', 'pub', 'public', 'readonly', 'register', 'require', 'resource', 'restrict',
  'self', 'shared', 'sizeof', 'smooth', 'static', 'std', 'subroutine', 'super', 'template',
  'this', 'throw', 'trait', 'try', 'type', 'typedef', 'typeof', 'union', 'unless', 'unsafe',
  'use', 'using', 'varying', 'virtual', 'volatile', 'wgsl', 'where', 'with', 'writeonly', 'yield',
]);

function stripComments(wgsl) {
  return wgsl.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/.*$/gm, '');
}

test('phase4a-toon: STYLE_PRESETS supports pbr, toon, and lowpoly with valid uniform packing', () => {
  assert.deepEqual(Object.keys(STYLE_PRESETS).sort(), ['lowpoly', 'pbr', 'toon']);
  assert.equal(STYLE_PRESETS.pbr.modeId, 0);
  assert.equal(STYLE_PRESETS.toon.modeId, 1);
  assert.equal(STYLE_PRESETS.lowpoly.modeId, 2);
  assert.equal(STYLE_PRESETS.toon.outlineEnabled, true);
  assert.equal(STYLE_PRESETS.toon.reactiveMaskValue, 1.0);
  assert.equal(STYLE_PRESETS.lowpoly.flatNormals, true);

  const cfg = resolveStyleConfig({ mode: 'toon', celBands: 4, useFaceSdf: true, proxyNormalBlend: 0.75 });
  assert.equal(cfg.mode, 'toon');
  assert.equal(cfg.celBands, 4);
  assert.equal(cfg.useFaceSdf, true);
  assert.equal(cfg.proxyNormalBlend, 0.75);

  const packed = packStyleUniforms(cfg);
  assert.ok(packed instanceof Float32Array);
  assert.equal(packed.length, 32);
  const u32 = new Uint32Array(packed.buffer);
  assert.equal(u32[0], 1); // toon modeId
  assert.equal(packed[1], 4); // celBands
  assert.equal(packed[7], 0.75); // proxyNormalBlend
  assert.equal(u32[15] & 1, 1); // useFaceSdf bit
  assert.equal(u32[15] & 4, 4); // outlineEnabled bit
});

test('phase4a-toon: cel ramp & SDF face-shadow threshold mask match expected stylized curves', () => {
  assert.equal(evalCelRampCpu(0.0, 1.0, 3, 0.05), 0);
  assert.equal(evalCelRampCpu(1.0, 0.0, 3, 0.05), 0); // shadow = 0 zeroes direct
  const mid = evalCelRampCpu(0.5, 1.0, 3, 0.05);
  const hi = evalCelRampCpu(0.95, 1.0, 3, 0.05);
  assert.ok(mid > 0.3 && mid < 0.7, `expected mid band ~0.5, got ${mid}`);
  assert.ok(hi > 0.9, `expected top band ~1.0, got ${hi}`);

  // Front-lit face (light aligned with headForward): threshold = 0 -> lit for any positive SDF
  const front = evalSdfFaceShadowCpu(0.4, [0, 0, 1], [0, 0, 1], [1, 0, 0]);
  assert.equal(front.threshold, 0);
  assert.ok(front.factor > 0.99);

  // Back-lit face (light opposite headForward): threshold = 1 -> shadowed for SDF < 0.9
  const back = evalSdfFaceShadowCpu(0.4, [0, 0, -1], [0, 0, 1], [1, 0, 0]);
  assert.equal(back.threshold, 1);
  assert.ok(back.factor < 0.01);

  // Left vs right side lighting triggers mirror UV flip
  const rightLit = evalSdfFaceShadowCpu(0.5, [1, 0, 0], [0, 0, 1], [1, 0, 0]);
  const leftLit = evalSdfFaceShadowCpu(0.5, [-1, 0, 0], [0, 0, 1], [1, 0, 0]);
  assert.equal(rightLit.flipU, false);
  assert.equal(leftLit.flipU, true);
});

test('phase4a-toon: TOON_SHADING_WGSL and JFA WGSL shaders satisfy all Phase 4A features & WebGPU 1.0 legality', () => {
  // Feature presence checks
  assert.ok(TOON_SHADING_WGSL.includes('fwidth('), 'cel ramp uses fwidth analytic AA');
  assert.ok(TOON_SHADING_WGSL.includes('@location(1) reactive: f32'), 'outputs TAAU reactive mask via fragment MRT');
  assert.ok(TOON_SHADING_WGSL.includes('evalFlattenedL2Sh'), 'evaluates flattened L2 SH GI');
  assert.ok(TOON_SHADING_WGSL.includes('shadowTintTex'), 'supports shadow tint map');
  assert.ok(TOON_SHADING_WGSL.includes('proxyNorm'), 'supports proxy normal transfer blending');
  assert.ok(TOON_SHADING_WGSL.includes('faceShadowTex') && TOON_SHADING_WGSL.includes('headForward') && TOON_SHADING_WGSL.includes('headRight'), 'supports SDF face-shadow threshold mask');
  assert.ok(TOON_SHADING_WGSL.includes('rimCol'), 'supports Fresnel rim light');

  assert.ok(JFA_SEED_WGSL.includes('texture_storage_2d<r32uint, write>'), 'JFA seed uses legal r32uint storage');
  assert.ok(JFA_STEP_WGSL.includes('texture_storage_2d<r32uint, write>'), 'JFA step uses legal r32uint ping-pong');
  assert.ok(JFA_OUTLINE_WGSL.includes('texture_storage_2d<rgba16float, write>'), 'JFA outline writes legal rgba16float');

  const illegalStorageRe = /texture_storage_\w+<\s*(r8unorm|rg8unorm|rg16float|rg16uint)\b/;
  for (const [name, code] of [
    ['TOON_SHADING_WGSL', TOON_SHADING_WGSL],
    ['JFA_SEED_WGSL', JFA_SEED_WGSL],
    ['JFA_STEP_WGSL', JFA_STEP_WGSL],
    ['JFA_OUTLINE_WGSL', JFA_OUTLINE_WGSL],
  ]) {
    assert.equal(illegalStorageRe.test(code), false, `${name} must not declare illegal storage format`);
    const tokens = stripComments(code).match(/\b[A-Za-z_][A-Za-z0-9_]*\b/g) || [];
    for (const tok of tokens) {
      assert.ok(!WGSL_RESERVED.has(tok), `${name} contains WGSL reserved keyword "${tok}"`);
    }
  }
});

test('phase4a-toon: JFA coordinate packing, step schedule, and StylizedOutlinePass execute cleanly with zero leaks', () => {
  assert.equal(unpackJfaCoord(JFA_EMPTY), null);
  const p = packJfaCoord(1919, 1079);
  assert.deepEqual(unpackJfaCoord(p), { x: 1919, y: 1079 });
  assert.deepEqual(computeJfaSteps(16), [16, 8, 4, 2, 1, 1]);

  const dev = makeDevice();
  const createdTex = [];
  const origTex = dev.createTexture.bind(dev);
  dev.createTexture = (desc) => { createdTex.push(desc); return origTex(desc); };

  const colorTex = dev.createTexture({ size: [320, 180, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING });
  const depthTex = dev.createTexture({ size: [320, 180, 1], format: 'depth32float', usage: GPUTextureUsage.TEXTURE_BINDING });
  const normalTex = dev.createTexture({ size: [320, 180, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING });

  log.errors.length = 0;
  const pass = new StylizedOutlinePass(dev, { width: 320, height: 180, outlineWidth: 2.5, maxRadius: 8 });
  const enc = dev.createCommandEncoder();
  const res = pass.execute(enc, {
    colorView: colorTex.createView({ dimension: '2d' }),
    depthView: depthTex.createView({ dimension: '2d' }),
    normalView: normalTex.createView({ dimension: '2d' }),
    near: 0.1,
    far: 500,
  });
  dev.queue.submit([enc.finish()]);

  assert.equal(log.errors.length, 0, `unexpected GPU errors: ${log.errors.join('; ')}`);
  assert.equal(res.unjittered, true);
  assert.equal(res.seedFormat, 'r32uint');
  assert.ok(res.outputView && res.seedView);

  // Resize & re-run
  pass.resize(640, 360);
  assert.equal(pass.width, 640);
  assert.equal(pass.height, 360);

  // Verify zero illegal STORAGE_BINDING texture creations
  const illegal = new Set(['r8unorm', 'rg8unorm', 'rg16float', 'rg16uint']);
  for (const td of createdTex) {
    if (illegal.has(td.format)) {
      assert.equal(Boolean(td.usage & GPUTextureUsage.STORAGE_BINDING), false, `illegal STORAGE_BINDING on ${td.format}`);
    }
  }

  pass.destroy();
  colorTex.destroy();
  depthTex.destroy();
  normalTex.destroy();
  assert.equal(memory(dev).bytes, 0, 'StylizedOutlinePass must destroy all GPU resources cleanly');
});
