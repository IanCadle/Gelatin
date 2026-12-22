import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { canvas, install, log } from './helpers/fake-gpu.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';
import { COMPOSITE_AGX_WGSL } from '../src/gpu/post-shaders.mjs';
import { buildCustomFieldPbrWgsl } from '../src/gpu/extra-shaders.mjs';
import { buildCustomFieldBakeWgsl } from '../src/gpu/pbr-baker.mjs';
import { compileMeshletFieldEval } from '../src/meshlet/stats.mjs';
import { buildVisBufferFieldResolveWgsl } from '../src/meshlet/visbuffer.mjs';
import { glFieldFs, prepareMountConfig } from '../src/viewer/viewer-io.mjs';
import { createScene, geom } from '../src/index.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));

install();

test('edgeSmoothing sets postParams.z=1 only when TAA/TAAU are off and gates smoothEdges in composite WGSL', async () => {
  assert.match(COMPOSITE_AGX_WGSL, /fn edgeLuma\(/);
  assert.match(COMPOSITE_AGX_WGSL, /fn smoothEdges\(/);
  assert.match(COMPOSITE_AGX_WGSL, /if\(u_frame\.postParams\.y==0\. && u_frame\.postParams\.z==1\.\)\{h=smoothEdges\(hUv,h,dSc\);\}/);

  const scene = createScene('outdoor');
  scene.add('box', geom.bevelBox(1, 1, 1, 0.02, 1), { color: '#787567' });
  const cam = { eye: [0, 1, 4], target: [0, 1, 0] };

  const rOff = new WebGpuCinemaRenderer({ msaa: 1, taa: false });
  const rOn = new WebGpuCinemaRenderer({ msaa: 1, taa: false, edgeSmoothing: true });
  const rTaa = new WebGpuCinemaRenderer({ msaa: 1, taa: true, edgeSmoothing: true });
  try {
    for (const r of [rOff, rOn, rTaa]) {
      await r.init(canvas());
      await r.setScene(scene);
      r.render(cam, 0, { force: true });
    }
    assert.equal(rOff._fF[318], 0, 'off by default');
    assert.equal(rOn._fF[317], 0, 'TAA weight is 0 when TAA is off');
    assert.equal(rOn._fF[318], 1, 'edgeSmoothing toggles postParams.z=1 when TAA/TAAU off');
    assert.notEqual(rTaa._fF[318], 1, 'TAA jitter takes precedence over edgeSmoothing');
  } finally {
    rOff.dispose();
    rOn.dispose();
    rTaa.dispose();
  }
});

test('edgeSmoothing and contactShadows route through HDR composite (not direct swapchain or direct RTT) when SSAO/SSGI/bloom are off', async () => {
  const scene = createScene({ preset: 'studio', bloomStrength: 0 });
  scene.add('box', geom.bevelBox(1, 1, 1, 0.02, 1), { color: '#787567' });
  const cam = { eye: [0, 1, 4], target: [0, 1, 0] };

  for (const [label, opts] of [
    ['edgeSmoothing', { msaa: 1, taa: false, ssao: false, ssgi: false, edgeSmoothing: true }],
    ['contactShadows', { msaa: 1, taa: false, ssao: false, ssgi: false, contactShadows: true }],
  ]) {
    const r = new WebGpuCinemaRenderer(opts);
    try {
      await r.init(canvas(320, 180));
      await r.setScene(scene);
      assert.equal(r._wantHdr(), true, `${label} requires HDR target`);
      r.render(cam, 0, { force: true });
      await r.whenReady();
      assert.ok(r._rt.h, `${label} allocates HDR target rt.h`);
      log.calls.length = 0;
      r.render(cam, 0.016, { force: true });
      const labels = log.calls.map((c) => c.pass?.label).filter(Boolean);
      assert.ok(labels.includes('hdr-opaque'), `${label} main draw uses hdr-opaque`);
      assert.ok(labels.includes('post-composite'), `${label} main draw runs post-composite`);
      assert.ok(!labels.includes('direct-opaque'), `${label} main draw must not bypass to direct-opaque`);
      log.calls.length = 0;
      const rtt = r.renderToTexture(cam, 0.032, { width: 160, height: 90, format: 'rgba8unorm' });
      assert.ok(rtt, `${label} renderToTexture succeeds`);
      const rttLabels = log.calls.map((c) => c.pass?.label).filter(Boolean);
      assert.ok(rttLabels.includes('post-composite'), `${label} RTT runs HDR post-composite`);
      rtt.destroy?.();
    } finally {
      r.dispose();
    }
  }
});

test('taaJitterScale scales Halton TAA jitter proportionally without changing default spread', async () => {
  const scene = createScene('outdoor');
  scene.add('box', geom.bevelBox(1, 1, 1, 0.02, 1), { color: '#787567' });
  const cam = { eye: [0, 1, 4], target: [0, 1, 0] };

  const rDef = new WebGpuCinemaRenderer({ msaa: 1, taa: true });
  const rHalf = new WebGpuCinemaRenderer({ msaa: 1, taa: true, taaJitterScale: 0.5 });
  const rZero = new WebGpuCinemaRenderer({ msaa: 1, taa: true, taaJitterScale: 0 });
  try {
    for (const r of [rDef, rHalf, rZero]) {
      await r.init(canvas(320, 180));
      await r.setScene(scene);
      r.render(cam, 0, { force: true });
      r.render(cam, 0.016, { force: true });
    }
    assert.ok(Math.abs(rDef._fF[318]) > 1e-6, 'default TAA applies non-zero Halton X jitter');
    assert.ok(Math.abs(rHalf._fF[318] - rDef._fF[318] * 0.5) < 1e-6, 'taaJitterScale=0.5 halves X jitter');
    assert.ok(Math.abs(rHalf._fF[319] - rDef._fF[319] * 0.5) < 1e-6, 'taaJitterScale=0.5 halves Y jitter');
    assert.equal(Math.abs(rZero._fF[318]), 0);
    assert.equal(Math.abs(rZero._fF[319]), 0);
  } finally {
    rDef.dispose();
    rHalf.dispose();
    rZero.dispose();
  }
});

test('mountViewer forwards contactShadows, taaMotionWeight, taaJitterScale, and edgeSmoothing without unknown-key warnings', () => {
  const warnings = [];
  const { rendererOptions } = prepareMountConfig(
    { contactShadows: true, taaMotionWeight: 0.35, taaJitterScale: 0.5, edgeSmoothing: true },
    (msg) => warnings.push(msg),
    (x) => x,
  );
  assert.deepEqual(warnings, []);
  assert.equal(rendererOptions.contactShadows, true);
  assert.equal(rendererOptions.taaMotionWeight, 0.35);
  assert.equal(rendererOptions.taaJitterScale, 0.5);
  assert.equal(rendererOptions.edgeSmoothing, true);
});

test('custom field WGSL binds materialId across PBR, baker, meshlet, VisBuffer, and GLSL paths (Naga valid)', async () => {
  const fieldWgsl = `struct G4FieldInput{pos:vec3f,materialId:u32};
struct G4MaterialOut{color:vec3f,roughness:f32,metallic:f32};
fn g4_eval_material(i:G4FieldInput)->G4MaterialOut{return G4MaterialOut(vec3f(f32(i.materialId)),0.5,0.0);}`;
  const shortWgsl = 'fn g4_eval_material(i:G4FieldInput)->G4MaterialOut{return G4MaterialOut(vec3f(f32(i.materialId)),0.5,0.0,0.0,vec3f(0.0),0.0);}';
  const glslField = `struct G4FieldInput{vec3 pos;uint materialId;};
struct G4MaterialOut{vec3 color;float roughness;float metallic;};
G4MaterialOut g4_eval_material(G4FieldInput i){return G4MaterialOut(vec3(float(i.materialId)),0.5,0.0);}`;
  const pbrWgsl = buildCustomFieldPbrWgsl(fieldWgsl, 'mesh');
  const shortPbrWgsl = buildCustomFieldPbrWgsl(shortWgsl, 'mesh');
  const bakeWgsl = buildCustomFieldBakeWgsl(fieldWgsl);
  const meshletEv = compileMeshletFieldEval(fieldWgsl);
  const visWgsl = buildVisBufferFieldResolveWgsl(fieldWgsl, true, false);
  const glFs = glFieldFs(glslField, []);
  assert.match(pbrWgsl, /let fi=G4FieldInput\(i\.worldPos\+u_frame\.rteOrigin\.xyz,i\.materialId\);/);
  assert.match(shortPbrWgsl, /,materialId:u32,vCol:vec4f\}/);
  assert.match(shortPbrWgsl, /,i\.materialId,i\.vCol\);/);
  assert.match(bakeWgsl, /let inp=G4FieldInput\(wp,u_bake\.layerId\);/);
  assert.match(meshletEv.body, /let fi=G4FieldInput\(i\.worldPos\+u_frame\.rteOrigin\.xyz,i\.mdata\.x\);/);
  assert.match(visWgsl, /let fi=G4FieldInput\(wp\+u_frame\.rteOrigin\.xyz,matId\);/);
  assert.match(glFs, /G4FieldInput\(\(wp\+RTE\.xyz\),0u\)/);

  const bridgePath = resolve(HERE, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs');
  if (!existsSync(bridgePath)) return;
  const bridge = await import(`file:///${bridgePath.replace(/\\/g, '/')}`);
  for (const [name, code] of [['pbr', pbrWgsl], ['shortPbr', shortPbrWgsl], ['bake', bakeWgsl], ['vis', visWgsl], ['composite', COMPOSITE_AGX_WGSL]]) {
    const res = await bridge.validateWgsl(code);
    assert.equal(res.ok, true, `Naga WGSL failed for ${name}: ${res.error}`);
  }
});
