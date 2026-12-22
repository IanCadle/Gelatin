// Stage 1 Item 1.10 (F28): Patterns stay put past 256 m (WebGPU + WebGL 2) & FrameUniforms 1,408 -> 1,664 B.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createScene, defineMaterial, geom } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';
import { COMMON_WGSL, FRAME_UNIFORM_BYTES, PBR_MESH_WGSL } from '../src/gpu/shaders-core.mjs';
import { buildCustomFieldPbrWgsl, withLiveUniforms } from '../src/gpu/extra-shaders.mjs';
import { createPlanarMirrorFieldGraph } from '../src/gpu/planar-mirror.mjs';
import { MESHLET_RENDER_WGSL } from '../src/meshlet/index.mjs';
import { buildMeshletFieldRenderWgsl } from '../src/meshlet/stats.mjs';
import { buildVisBufferFieldResolveWgsl } from '../src/meshlet/visbuffer.mjs';
import { WebGl2FallbackRenderer } from '../src/viewer/webgl2.mjs';
import { canvas as fakeGpuCanvas, install as installFakeGpu } from './helpers/fake-gpu.mjs';
import { webgl2Canvas } from './helpers/fake-webgl2.mjs';

const WORLD_PT = [260.35, 1.2, -3.7];

function makeNoiseMaterial() {
  return defineMaterial(({ pos, cameraPos, noise, mix, color }) => {
    const n = noise(pos.mul(0.37));
    const rel = pos.sub(cameraPos).length().mul(0.01).clamp(0, 1);
    return {
      color: mix(color('#2a4d69'), color('#e7d4b5'), n),
      roughness: mix(0.2, 0.9, rel),
      metallic: 0,
      height: n.mul(0.05),
    };
  }, { id: 'world-noise-mat' });
}

function makeWorldDisplacedMaterial() {
  return defineMaterial(({ pos, cameraPos, noise, vec3 }) => {
    const n = noise(pos.mul(0.37));
    const rel = pos.sub(cameraPos).length().mul(0.01).clamp(0, 1);
    return {
      positionOffset: vec3(0, n.mul(0.25), 0),
      displacementSpace: 'world',
      color: vec3(n, rel, 0.5),
      roughness: 0.5,
      metallic: 0,
    };
  }, { id: 'world-disp-mat' });
}

async function withGpu(fn) {
  const prevDesc = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  installFakeGpu({ workDone: () => Promise.resolve() });
  try {
    return await fn();
  } finally {
    if (prevDesc) Object.defineProperty(globalThis, 'navigator', prevDesc);
    else delete globalThis.navigator;
  }
}

function readInstanceWorldPos(r) {
  const buf = r._world?.instances?.buffer;
  assert.ok(buf, 'renderer must allocate instance buffer');
  const f = new Float32Array(buf.mem.buffer, buf.mem.byteOffset, Math.floor(buf.mem.byteLength / 4));
  // RenderInstanceGpu: m0 (row 0, m0.w = tx), m1 (row 1, m1.w = ty), m2 (row 2, m2.w = tz), ids.
  return [f[3], f[7], f[11]];
}

function readFrameF32(r) {
  assert.ok(r._frameBuffer?.mem, 'frame uniform buffer must have written bytes');
  return new Float32Array(r._frameBuffer.mem.buffer, r._frameBuffer.mem.byteOffset, Math.floor(r._frameBuffer.mem.byteLength / 4));
}

test('1.10 WebGPU: frame uniform block is 1,664 bytes with rteOrigin + reserved fields', async () => {
  assert.equal(FRAME_UNIFORM_BYTES, 1664, 'FRAME_UNIFORM_BYTES must grow once from 1,408 to 1,664 bytes');
  for (const field of [
    'rteOrigin:vec4f',
    'shadowViewProj2:mat4x4f',
    'shadowViewProj3:mat4x4f',
    'shadowExtra:vec4f',
    'shadowBiasExtra:vec4f',
    'hazeParams0:vec4f',
    'hazeParams1:vec4f',
    'photoParams:vec4f',
    'reserved0:vec4f',
    'reserved1:vec4f',
  ]) {
    assert.ok(COMMON_WGSL.includes(field), `FrameUniforms must declare ${field}`);
  }

  await withGpu(async () => {
    const r = new WebGpuCinemaRenderer({ shadows: false, ssao: false, taa: false });
    await r.init(fakeGpuCanvas(128, 128));
    const sc = createScene('studio');
    sc.add('block', geom.bevelBox(1, 1, 1), makeNoiseMaterial(), { pos: WORLD_PT });
    r.setScene(sc);

    // Below 256 m: RTE off -> rteOrigin == (0, 0, 0, 0)
    assert.equal(r.render({ eye: [250, 2, 10], target: WORLD_PT }, 0), true);
    await r.getLastSubmissionPromise();
    assert.equal(r._frameBuffer.size, 1664, 'GPU frame buffer must be 1,664 bytes');
    assert.equal(r._frameData.byteLength, 1664, 'CPU frame backing buffer must be 1,664 bytes');
    let f = readFrameF32(r);
    assert.deepEqual([f[352], f[353], f[354], f[355]], [0, 0, 0, 0], 'rteOrigin must be 0 when RTE is inactive');

    // Past 256 m: RTE activates -> rteOrigin == (256, 0, 0, 0)
    assert.equal(r.render({ eye: [257, 2, 10], target: WORLD_PT }, 0.016), true);
    await r.getLastSubmissionPromise();
    f = readFrameF32(r);
    assert.deepEqual([f[352], f[353], f[354], f[355]], [256, 0, 0, 0], 'rteOrigin must carry the active 256 m world origin');

    // Back below 128 m hysteresis: RTE deactivates -> rteOrigin == (0, 0, 0, 0)
    assert.equal(r.render({ eye: [120, 2, 10], target: [120, 0, 0] }, 0.032), true);
    await r.getLastSubmissionPromise();
    f = readFrameF32(r);
    assert.deepEqual([f[352], f[353], f[354], f[355]], [0, 0, 0, 0], 'rteOrigin must reset to 0 when RTE turns off');

    r.dispose();
  });
});

test('1.10 WebGPU: defineMaterial pos, cameraPos, world displacement, meshlet, and planar mirror stay locked across an origin shift', async () => {
  const mat = makeNoiseMaterial();
  const dispMat = makeWorldDisplacedMaterial();

  const meshWgsl = buildCustomFieldPbrWgsl(mat.fieldGraph.wgsl, 'mesh', { ast: mat.fieldGraph.ast });
  const fiCall = meshWgsl.match(/let fi=G4FieldInput\(([^;]+)\);/)?.[1] ?? '';
  assert.ok(fiCall.includes('i.worldPos+u_frame.rteOrigin.xyz'), `mesh fragment G4FieldInput.pos must add u_frame.rteOrigin.xyz (got: ${fiCall})`);
  assert.ok(fiCall.includes('u_frame.camPosTime.xyz+u_frame.rteOrigin.xyz'), `mesh fragment G4FieldInput.cameraPos must add u_frame.rteOrigin.xyz (got: ${fiCall})`);

  // World-space vertex displacement paths (mesh, skinned, scatter) must feed world pos into G4FieldVertexIn
  for (const mode of ['mesh', 'skinned', 'scatter']) {
    const wgsl = buildCustomFieldPbrWgsl(dispMat.fieldGraph.wgsl, mode, {
      ast: dispMat.fieldGraph.ast,
      displacementSpace: 'world',
    });
    const fviCall = wgsl.match(/let fvi=G4FieldVertexIn\(([^;]+)\);/)?.[1] ?? '';
    assert.ok(fviCall.startsWith('bp+u_frame.rteOrigin.xyz,'), `${mode} world displacement G4FieldVertexIn.pos must add u_frame.rteOrigin.xyz (got: ${fviCall})`);
  }

  // Forward meshlet & VisBuffer field resolve paths must also add u_frame.rteOrigin.xyz to pos and cameraPos
  const meshletFwdWgsl = buildMeshletFieldRenderWgsl(mat.fieldGraph.wgsl, '', '', '');
  const meshletFi = meshletFwdWgsl.match(/let fi=G4FieldInput\(([^;]+)\);/)?.[1] ?? '';
  assert.ok(meshletFi.includes('u_frame.rteOrigin.xyz'), `meshlet forward G4FieldInput must add u_frame.rteOrigin.xyz (got: ${meshletFi})`);
  assert.ok(meshletFi.includes('u_frame.camPosTime.xyz+u_frame.rteOrigin.xyz'), `meshlet forward cameraPos must add u_frame.rteOrigin.xyz (got: ${meshletFi})`);

  const visFieldWgsl = buildVisBufferFieldResolveWgsl(mat.fieldGraph.wgsl, true, false);
  const visFi = visFieldWgsl.match(/let fi=G4FieldInput\(([^;]+)\);/)?.[1] ?? '';
  assert.ok(visFi.includes('wp+u_frame.rteOrigin.xyz'), `VisBuffer field G4FieldInput.pos must add u_frame.rteOrigin.xyz (got: ${visFi})`);
  assert.ok(visFi.includes('u_frame.camPosTime.xyz+u_frame.rteOrigin.xyz'), `VisBuffer field G4FieldInput.cameraPos must add u_frame.rteOrigin.xyz (got: ${visFi})`);

  // Planar mirror reflViewProj is RTE-shifted, so PLANAR_MIRROR_FIELD_WGSL must project (fi.pos - u_frame.rteOrigin.xyz)
  const mirrorGraph = createPlanarMirrorFieldGraph();
  const mirrorWgsl = buildCustomFieldPbrWgsl(withLiveUniforms(mirrorGraph.wgsl, mirrorGraph.uniforms), 'mesh', {
    textures: mirrorGraph.textures,
  });
  assert.ok(mirrorWgsl.includes('fi.pos - u_frame.rteOrigin.xyz'), 'planar mirror shader must convert world fi.pos back to RTE for RTE reflVp');

  // End-to-end numerical check against actual renderer uploads across an origin shift (hysteresis gives identical camera pose at origin 0 vs -256!)
  await withGpu(async () => {
    const negPt = [-205.35, 1.2, -3.7];
    const r = new WebGpuCinemaRenderer({ shadows: false, ssao: false, taa: false });
    await r.init(fakeGpuCanvas(128, 128));
    const sc = createScene('studio');
    sc.add('block', geom.bevelBox(1, 1, 1), mat, { pos: negPt });
    r.setScene(sc);

    const evalAtGpuState = () => {
      const f = readFrameF32(r);
      const instRte = readInstanceWorldPos(r);
      const rte = [f[352] || 0, f[353] || 0, f[354] || 0];
      const camRte = [f[48], f[49], f[50]];
      const addsRte = fiCall.includes('u_frame.rteOrigin.xyz');
      const pos = addsRte
        ? [Math.fround(instRte[0] + rte[0]), Math.fround(instRte[1] + rte[1]), Math.fround(instRte[2] + rte[2])]
        : instRte;
      const cameraPos = addsRte
        ? [Math.fround(camRte[0] + rte[0]), Math.fround(camRte[1] + rte[1]), Math.fround(camRte[2] + rte[2])]
        : camRte;
      const sample = mat.fieldGraph.cpu({ pos, cameraPos, normal: [0, 1, 0], uv: [0.5, 0.5] });
      const diff = [pos[0] - cameraPos[0], pos[1] - cameraPos[1], pos[2] - cameraPos[2]];
      return { pos, cameraPos, diff, sample, rte };
    };

    const sameEye = [-200, 2, 10];
    // Frame 1: RTE off at x = -200 (rteOrigin = [0, 0, 0])
    assert.equal(r.render({ eye: sameEye, target: negPt }, 0), true);
    await r.getLastSubmissionPromise();
    const beforeShift = evalAtGpuState();
    assert.deepEqual(beforeShift.rte, [0, 0, 0]);

    // Frame 2: cross -256 m so RTE activates (floor(-280 / 256) * 256 = -512)
    assert.equal(r.render({ eye: [-280, 2, 10], target: negPt }, 0.016), true);
    await r.getLastSubmissionPromise();
    const past256 = evalAtGpuState();
    assert.deepEqual(past256.rte, [-512, 0, 0]);

    // Frame 3: return to x = -200 (hysteresis keeps RTE active with floor(-200 / 256) * 256 = -256 at the exact same camera pose!)
    assert.equal(r.render({ eye: sameEye, target: negPt }, 0.032), true);
    await r.getLastSubmissionPromise();
    const afterShift = evalAtGpuState();
    assert.deepEqual(afterShift.rte, [-256, 0, 0]);

    for (let k = 0; k < 3; k++) {
      assert.ok(Math.abs(beforeShift.pos[k] - afterShift.pos[k]) < 1e-4, `world pos[${k}] changed across origin shift: ${beforeShift.pos[k]} vs ${afterShift.pos[k]}`);
      assert.ok(Math.abs(beforeShift.pos[k] - past256.pos[k]) < 1e-4, `world pos[${k}] changed past 256 m: ${beforeShift.pos[k]} vs ${past256.pos[k]}`);
      assert.ok(Math.abs(beforeShift.diff[k] - afterShift.diff[k]) < 1e-4, `(pos - cameraPos)[${k}] changed across origin shift: ${beforeShift.diff[k]} vs ${afterShift.diff[k]}`);
      assert.ok(Math.abs(beforeShift.sample.color[k] - afterShift.sample.color[k]) < 1e-5, `noise color[${k}] changed across origin shift: ${beforeShift.sample.color[k]} vs ${afterShift.sample.color[k]}`);
      assert.ok(Math.abs(beforeShift.sample.color[k] - past256.sample.color[k]) < 1e-5, `noise color[${k}] changed past 256 m: ${beforeShift.sample.color[k]} vs ${past256.sample.color[k]}`);
    }
    assert.ok(Math.abs(beforeShift.sample.height - afterShift.sample.height) < 1e-5, `noise height changed across shift: ${beforeShift.sample.height} vs ${afterShift.sample.height}`);
    assert.ok(Math.abs(beforeShift.sample.roughness - afterShift.sample.roughness) < 1e-5, `pos-cameraPos roughness changed across shift: ${beforeShift.sample.roughness} vs ${afterShift.sample.roughness}`);

    r.dispose();
  });
});

test('1.10 WebGPU: triplanar coordinates add u_frame.rteOrigin.xyz in PBR and meshlet shaders', () => {
  assert.ok(
    PBR_MESH_WGSL.includes('let twp=i.worldPos+u_frame.rteOrigin.xyz;')
      && PBR_MESH_WGSL.includes('vec2f(dot(twp,R),dot(twp,D))'),
    'PBR_MESH_WGSL triplanar must project world-space (i.worldPos + u_frame.rteOrigin.xyz)',
  );
  assert.ok(
    MESHLET_RENDER_WGSL.includes('let tp=(i.worldPos+u_frame.rteOrigin.xyz)*us;'),
    'MESHLET_RENDER_WGSL triplanar must scale world-space (i.worldPos + u_frame.rteOrigin.xyz)',
  );
});

test('1.10 WebGL 2: defineMaterial pos and cameraPos stay locked past 256 m and never slide with the camera', async () => {
  const canvas = webgl2Canvas(128, 128);
  const r = new WebGl2FallbackRenderer(canvas, { shadows: false });
  await r.init(canvas);

  const mat = makeNoiseMaterial();
  const sc = createScene('studio');
  sc.add('block', geom.bevelBox(1, 1, 1), mat, { pos: WORLD_PT });
  r.setScene(sc);

  const renderAndRead = (eye) => {
    canvas.gl.calls.length = 0;
    r.render({ eye, target: WORLD_PT }, 0);
    const draw = canvas.gl.calls.find((c) => c.kind === 'drawElements' && c.program.src.includes('g4_eval_material'));
    assert.ok(draw, 'WebGL 2 must draw the defineMaterial object');
    const fiMatch = draw.program.src.match(/g4_eval_material\(G4FieldInput\(([^\n]+)\)(?:,G4FieldUniforms|\)\s*;)/);
    assert.ok(fiMatch, 'WebGL 2 field fragment shader must construct G4FieldInput(...)');
    const fiText = fiMatch[1];
    assert.ok(fiText.includes('(wp+RTE.xyz)'), `WebGL 2 G4FieldInput.pos must add RTE.xyz (got: ${fiText})`);
    assert.ok(fiText.includes('(E[0].xyz+RTE.xyz)'), `WebGL 2 G4FieldInput.cameraPos must add RTE.xyz (got: ${fiText})`);
    const W = draw.uniforms.get('W');
    const E = draw.uniforms.get('E');
    const RTE = draw.uniforms.get('RTE');
    assert.ok(Array.isArray(RTE) && RTE.length >= 4, `WebGL 2 must upload RTE vec4 uniform (got: ${JSON.stringify(RTE)})`);
    const wp = [W[12], W[13], W[14]];
    const e0 = [E[0], E[1], E[2]];
    const pos = [Math.fround(wp[0] + RTE[0]), Math.fround(wp[1] + RTE[1]), Math.fround(wp[2] + RTE[2])];
    const cameraPos = [Math.fround(e0[0] + RTE[0]), Math.fround(e0[1] + RTE[1]), Math.fround(e0[2] + RTE[2])];
    const diff = [pos[0] - cameraPos[0], pos[1] - cameraPos[1], pos[2] - cameraPos[2]];
    const sample = mat.fieldGraph.cpu({ pos, cameraPos, normal: [0, 1, 0], uv: [0.5, 0.5] });
    return { pos, cameraPos, diff, sample, rte: RTE.slice(0, 3) };
  };

  const eyeNear = [200, 2, 10];   // hypot ~200.26 <= 256 -> RTE off
  const eyeFar1 = [260, 2, 10];   // hypot ~260.20 > 256  -> RTE on (origin = eye)
  const eyeFar2 = [263.4, 2, 10]; // camera moves past 256 m -> origin moves with eye

  const sNear = renderAndRead(eyeNear);
  const sFar1 = renderAndRead(eyeFar1);
  const sFar2 = renderAndRead(eyeFar2);

  assert.deepEqual(sNear.rte, [0, 0, 0], 'WebGL 2 RTE uniform must be 0 within 256 m');
  assert.deepEqual(sFar1.rte, eyeFar1.map(Math.fround), 'WebGL 2 RTE uniform must equal camera eye past 256 m');
  assert.deepEqual(sFar2.rte, eyeFar2.map(Math.fround), 'WebGL 2 RTE uniform must update as camera moves past 256 m');

  for (let k = 0; k < 3; k++) {
    assert.ok(Math.abs(sNear.pos[k] - WORLD_PT[k]) < 1e-3, `WebGL 2 pos[${k}] within 256 m`);
    assert.ok(Math.abs(sFar1.pos[k] - WORLD_PT[k]) < 1e-3, `WebGL 2 pos[${k}] past 256 m jumped: ${sFar1.pos[k]} vs ${WORLD_PT[k]}`);
    assert.ok(Math.abs(sFar2.pos[k] - WORLD_PT[k]) < 1e-3, `WebGL 2 pos[${k}] slid with camera: ${sFar2.pos[k]} vs ${WORLD_PT[k]}`);
    assert.ok(Math.abs(sFar1.diff[k] - (WORLD_PT[k] - eyeFar1[k])) < 1e-3, `WebGL 2 (pos - cameraPos)[${k}] at eyeFar1`);
    assert.ok(Math.abs(sFar2.diff[k] - (WORLD_PT[k] - eyeFar2[k])) < 1e-3, `WebGL 2 (pos - cameraPos)[${k}] at eyeFar2`);
    assert.ok(Math.abs(sNear.sample.color[k] - sFar1.sample.color[k]) < 1e-5, `WebGL 2 noise color[${k}] changed at 256 m`);
    assert.ok(Math.abs(sFar1.sample.color[k] - sFar2.sample.color[k]) < 1e-5, `WebGL 2 noise color[${k}] slid with camera`);
  }
  assert.ok(Math.abs(sNear.sample.height - sFar1.sample.height) < 1e-5, 'WebGL 2 noise height unchanged across 256 m');
  assert.ok(Math.abs(sFar1.sample.height - sFar2.sample.height) < 1e-5, 'WebGL 2 noise height unchanged as camera moves');

  r.dispose();
});

test('1.10 WebGL 2 UBO: FrameBlock packs vec4 RTE at offset 104 floats (432 bytes total)', async () => {
  const baseCanvas = webgl2Canvas(128, 128);
  const uboWrites = [];
  const uboGl = new Proxy(baseCanvas.gl, {
    get(target, key) {
      if (key === 'UNIFORM_BUFFER') return 0x8a11;
      if (key === 'getUniformBlockIndex') return (_p, name) => (name === 'FrameBlock' ? 0 : name === 'LightBlock' ? 1 : 0xffffffff);
      if (key === 'uniformBlockBinding') return () => {};
      if (key === 'bindBufferBase') return () => {};
      if (key === 'bufferSubData') {
        return (t, off, data) => {
          if (t === 0x8a11 && data.byteLength === 108 * 4) uboWrites.push(new Float32Array(data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength)));
          return target.bufferSubData(t, off, data);
        };
      }
      return target[key];
    },
  });
  const canvas = { ...baseCanvas, gl: uboGl, getContext: (k) => (k === 'webgl2' ? uboGl : null) };
  const r = new WebGl2FallbackRenderer(canvas, { shadows: false });
  await r.init(canvas);
  const sc = createScene('studio');
  sc.add('block', geom.bevelBox(1, 1, 1), makeNoiseMaterial(), { pos: WORLD_PT });
  r.setScene(sc);

  r.render({ eye: [260, 2, 10], target: WORLD_PT }, 0);
  const draw = baseCanvas.gl.calls.find((c) => c.kind === 'drawElements' && c.program.src.includes('g4_eval_material'));
  assert.ok(draw, 'WebGL 2 UBO path must draw defineMaterial object');
  assert.ok(draw.program.src.includes('layout(std140) uniform FrameBlock{vec4 E[16];vec4 H[10];vec4 RTE;};'), 'FrameBlock UBO must declare trailing vec4 RTE');
  const frameBuf = uboWrites.at(-1);
  assert.ok(frameBuf && frameBuf.length === 108, 'FrameBlock UBO upload must be 108 floats (432 bytes)');
  assert.deepEqual([frameBuf[104], frameBuf[105], frameBuf[106], frameBuf[107]], [260, 2, 10, 0], 'UBO RTE slot must carry active eye origin');
  r.dispose();
});

test('1.10 WGSL: Naga 31.0.1 validates updated FrameUniforms, triplanar, custom field, world displacement, mirror, and meshlet shaders', async (t) => {
  const fs = await import('node:fs');
  const path = await import('node:path');
  const loaderPath = path.resolve(process.cwd(), '../gelatin-three-bridge/packages/core/test/helpers/naga.mjs');
  if (!fs.existsSync(loaderPath)) {
    t.skip('Sibling gelatin-three-bridge Naga WASM validator not present');
    return;
  }
  const { validateWgsl } = await import(`file://${loaderPath.replace(/\\/g, '/')}`);
  const mat = makeNoiseMaterial();
  const dispMat = makeWorldDisplacedMaterial();
  const mirrorGraph = createPlanarMirrorFieldGraph();
  const cases = [
    ['PBR_MESH_WGSL', PBR_MESH_WGSL],
    ['custom field mesh', buildCustomFieldPbrWgsl(mat.fieldGraph.wgsl, 'mesh', { ast: mat.fieldGraph.ast })],
    ['custom field world disp mesh', buildCustomFieldPbrWgsl(dispMat.fieldGraph.wgsl, 'mesh', { ast: dispMat.fieldGraph.ast, displacementSpace: 'world' })],
    ['custom field world disp skinned', buildCustomFieldPbrWgsl(dispMat.fieldGraph.wgsl, 'skinned', { ast: dispMat.fieldGraph.ast, displacementSpace: 'world' })],
    ['custom field world disp scatter', buildCustomFieldPbrWgsl(dispMat.fieldGraph.wgsl, 'scatter', { ast: dispMat.fieldGraph.ast, displacementSpace: 'world' })],
    ['PLANAR_MIRROR_FIELD_WGSL', buildCustomFieldPbrWgsl(withLiveUniforms(mirrorGraph.wgsl, mirrorGraph.uniforms), 'mesh', { textures: mirrorGraph.textures })],
    ['MESHLET_RENDER_WGSL', MESHLET_RENDER_WGSL],
    ['buildVisBufferFieldResolveWgsl', buildVisBufferFieldResolveWgsl(mat.fieldGraph.wgsl, true, false)],
  ];
  for (const [label, wgsl] of cases) {
    const res = await validateWgsl(wgsl);
    assert.equal(res.ok, true, `Naga 31.0.1 failed on ${label}: ${res.error ?? JSON.stringify(res)}`);
  }
});
