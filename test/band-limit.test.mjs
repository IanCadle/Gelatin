import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createScene, defineMaterial, geom, srgbToLinear } from '../src/index.mjs';
import { normalizeMaterial } from '../src/core/index.mjs';
import { analyzeFieldGraph, buildDisplacedVertexWgsl, evalGraphCpu } from '../src/field/index.mjs';
import { buildCustomFieldPbrWgsl } from '../src/gpu/extra-shaders.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';
import { buildMeshletHierarchy, attachMeshletRuntime } from '../src/meshlet/index.mjs';
import { buildVisBufferFieldResolveWgsl } from '../src/meshlet/visbuffer.mjs';
import { glFieldFs } from '../src/viewer/viewer-io.mjs';
import { renderSoftware } from '../src/viewer/software.mjs';
import { canvas, install, log } from './helpers/fake-gpu.mjs';

function makeRng(seed = 20260501) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return (s >>> 8) / 16777216;
  };
}

function sampleMeanAndStd(fn, count = 1600, seed = 42) {
  const rnd = makeRng(seed);
  let sum = 0;
  let sum2 = 0;
  for (let i = 0; i < count; i++) {
    const v = fn(rnd() * 40 - 20, rnd() * 40 - 20, rnd() * 40 - 20);
    sum += v;
    sum2 += v * v;
  }
  const mean = sum / count;
  return { mean, std: Math.sqrt(Math.max(0, sum2 / count - mean * mean)) };
}

function surfaceStats(render, targetPickId) {
  const { rgba, pickIds } = render;
  let count = 0;
  let sumR = 0, sumG = 0, sumB = 0;
  let sumL = 0, sumL2 = 0;
  for (let i = 0; i < pickIds.length; i++) {
    if (pickIds[i] !== targetPickId) continue;
    const r = srgbToLinear(rgba[i * 4] / 255);
    const g = srgbToLinear(rgba[i * 4 + 1] / 255);
    const b = srgbToLinear(rgba[i * 4 + 2] / 255);
    const l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    sumR += r; sumG += g; sumB += b;
    sumL += l; sumL2 += l * l;
    count++;
  }
  const meanL = count ? sumL / count : 0;
  return {
    count,
    meanRgb: count ? [sumR / count, sumG / count, sumB / count] : [0, 0, 0],
    meanL,
    stdL: count ? Math.sqrt(Math.max(0, sumL2 / count - meanL * meanL)) : 0,
  };
}

function roughnessAovMean(render, targetPickId) {
  const { rgba, pickIds } = render;
  let count = 0;
  let sum = 0;
  for (let i = 0; i < pickIds.length; i++) {
    if (pickIds[i] !== targetPickId) continue;
    sum += rgba[i * 4] / 255;
    count++;
  }
  return count ? sum / count : 0;
}

test('5.1: bandLimit is opt-in (off by default) and produces zero warnings in defineMaterial & normalizeMaterial', () => {
  const plain = defineMaterial(({ pos, fbm, mix, color }) => ({
    color: mix(color('#202830'), color('#d8e0e8'), fbm(pos.mul(8), 4)),
    roughness: 0.4,
  }), { id: 'bl-default-off' });

  assert.equal(Boolean(plain.fieldGraph.bandLimit), false, 'bandLimit must be off by default');
  assert.doesNotMatch(plain.fieldGraph.wgsl, /\bdpPos\b|\bdpUv\b|\bdpLocalPos\b/);
  assert.doesNotMatch(plain.fieldGraph.glsl, /\bdpPos\b|\bdpUv\b|\bdpLocalPos\b/);

  const warnSeen = [];
  const origWarn = console.warn;
  console.warn = (...a) => warnSeen.push(a.join(' '));
  let mat;
  try {
    mat = defineMaterial(({ pos, fbm, mix, color }) => ({
      color: mix(color('#202830'), color('#d8e0e8'), fbm(pos.mul(8), 4)),
      roughness: 0.4,
    }), { id: 'bl-opt-in', bandLimit: true });
  } finally {
    console.warn = origWarn;
  }

  assert.deepEqual(warnSeen, [], `defineMaterial({ bandLimit: true }) must emit 0 warnings, got ${JSON.stringify(warnSeen)}`);
  assert.equal(mat.fieldGraph.bandLimit, true);
  assert.notEqual(mat.hash, plain.hash, 'bandLimit: true must produce a distinct material hash');

  const issues = [];
  normalizeMaterial(mat, (issue) => issues.push(issue));
  assert.deepEqual(issues, [], `normalizeMaterial must emit 0 warnings on bandLimit material, got ${JSON.stringify(issues)}`);
});

test('5.1: CPU (JIT + CSP evalGraphCpu) band-limits noise, fbm, ridged, voronoi, and checker with preserved near/far mean and unchanged close-up', () => {
  const cases = [
    ['noise3D(pos)', ({ pos, noise3D }) => ({ color: noise3D(pos.mul(10)), roughness: 0.5 }), (x, y, z, dp) => ({ pos: [x, y, z], dpPos: [dp, dp, dp] }), 0.025],
    ['noise2D(uv)', ({ uv, noise2D }) => ({ color: noise2D(uv.mul(10)), roughness: 0.5 }), (x, y, _z, dp) => ({ uv: [x, y], dpUv: [dp, dp] }), 0.025],
    ['noise3D(localPos)', ({ localPos, noise3D }) => ({ color: noise3D(localPos.mul(10)), roughness: 0.5 }), (x, y, z, dp) => ({ localPos: [x, y, z], dpLocalPos: [dp, dp, dp] }), 0.025],
    ['fbm3D(pos)', ({ pos, fbm }) => ({ color: fbm(pos.mul(8), 4), roughness: 0.5 }), (x, y, z, dp) => ({ pos: [x, y, z], dpPos: [dp, dp, dp] }), 0.025],
    ['fbm2D(uv)', ({ uv, fbm }) => ({ color: fbm(uv.mul(8), 4), roughness: 0.5 }), (x, y, _z, dp) => ({ uv: [x, y], dpUv: [dp, dp] }), 0.025],
    ['ridged3D(pos)', ({ pos, ridged }) => ({ color: ridged(pos.mul(8), 4), roughness: 0.5 }), (x, y, z, dp) => ({ pos: [x, y, z], dpPos: [dp, dp, dp] }), 0.03],
    ['ridged2D(uv)', ({ uv, ridged }) => ({ color: ridged(uv.mul(8), 4), roughness: 0.5 }), (x, y, _z, dp) => ({ uv: [x, y], dpUv: [dp, dp] }), 0.03],
    ['voronoi3D(pos)', ({ pos, voronoi }) => ({ color: voronoi(pos.mul(6)), roughness: 0.5 }), (x, y, z, dp) => ({ pos: [x, y, z], dpPos: [dp, dp, dp] }), 0.03],
    ['voronoi2D(uv)', ({ uv, voronoi }) => ({ color: voronoi(uv.mul(6)), roughness: 0.5 }), (x, y, _z, dp) => ({ uv: [x, y], dpUv: [dp, dp] }), 0.03],
    ['voronoiEdge(uv)', ({ uv, voronoi }) => ({ color: voronoi(uv.mul(6), 'edge'), roughness: 0.5 }), (x, y, _z, dp) => ({ uv: [x, y], dpUv: [dp, dp] }), 0.025],
    ['voronoiCell(pos)', ({ pos, voronoi }) => ({ color: voronoi(pos.mul(6), 'cell'), roughness: 0.5 }), (x, y, z, dp) => ({ pos: [x, y, z], dpPos: [dp, dp, dp] }), 0.03],
    ['checker(pos flat y=0)', ({ pos, checker }) => ({ color: checker(pos.mul(10)), roughness: 0.5 }), (x, _y, z, dp) => ({ pos: [x, 0, z], dpPos: [dp, 0, dp] }), 0.03],
    ['checker(uv)', ({ uv, checker }) => ({ color: checker(uv.mul(10)), roughness: 0.5 }), (x, y, _z, dp) => ({ uv: [x, y], dpUv: [dp, dp] }), 0.03],
  ];

  for (const [label, builder, mkCtx, meanTol] of cases) {
    const rawMat = defineMaterial(builder, { id: `raw_${label}` });
    const blMat = defineMaterial(builder, { id: `bl_${label}`, bandLimit: true });
    const graph = analyzeFieldGraph(blMat.fieldGraph.ast, { bandLimit: true });

    // Close-up (dp = 0): bit-identical / unchanged vs non-band-limited
    for (let i = 0; i < 16; i++) {
      const ctx0 = mkCtx(0.37 + i * 0.41, 0.23 - i * 0.19, 0.61 + i * 0.29, 0);
      const a = rawMat.fieldGraph.cpu(ctx0).color[0];
      const b = blMat.fieldGraph.cpu(ctx0).color[0];
      const csp = evalGraphCpu(graph, ctx0, { bandLimit: true }).color[0];
      assert.ok(Math.abs(a - b) < 1e-6, `${label}: close-up dp=0 must not change (raw=${a}, bl=${b})`);
      assert.ok(Math.abs(b - csp) < 1e-6, `${label}: CSP evalGraphCpu must match JIT cpu at dp=0 (jit=${b}, csp=${csp})`);
    }

    // Far away (dp = 0.5 => pattern fw >= 3.0): variance collapses, mean matches near!
    const near = sampleMeanAndStd((x, y, z) => blMat.fieldGraph.cpu(mkCtx(x, y, z, 0)).color[0], 1800, 101);
    const far = sampleMeanAndStd((x, y, z) => blMat.fieldGraph.cpu(mkCtx(x, y, z, 0.5)).color[0], 400, 202);
    const farCsp = evalGraphCpu(graph, mkCtx(1.23, 0.45, -2.34, 0.5), { bandLimit: true }).color[0];
    const farJit = blMat.fieldGraph.cpu(mkCtx(1.23, 0.45, -2.34, 0.5)).color[0];

    assert.ok(Math.abs(farJit - farCsp) < 1e-6, `${label}: CSP evalGraphCpu must match JIT cpu far away (${farJit} vs ${farCsp})`);
    assert.ok(near.std > 0.05, `${label}: sanity check near pattern has variation (std=${near.std.toFixed(4)})`);
    assert.ok(far.std < 1e-5, `${label}: far pattern must calm down completely (far std=${far.std.toFixed(6)})`);
    assert.ok(
      Math.abs(far.mean - near.mean) < meanTol,
      `${label}: far mean (${far.mean.toFixed(4)}) must match near mean (${near.mean.toFixed(4)}) within ${meanTol}`
    );
  }
});

test('5.1: NO fwidth/dpdx/dpdy inside graph or loops (DAG + control-flow Loop), and analytical AD bump is preserved', () => {
  // 1. Standard DAG material with pos-based procedural height -> exact analytical AD bump preserved
  const dagMat = defineMaterial(({ pos, fbm, ridged, mix, color }) => {
    const base = fbm(pos.mul(6), 4);
    const ridge = ridged(pos.mul(14), 3);
    return {
      color: mix(color('#332b24'), color('#b8aa96'), base),
      roughness: 0.3,
      height: base.mul(0.06).add(ridge.mul(0.04)),
    };
  }, { id: 'bl-dag-ad', bandLimit: true });

  assert.equal(dagMat.fieldGraph.hasAnalyticalHeightGrad, true, 'bandLimit must preserve analytical AD height gradient');
  assert.equal(dagMat.fieldGraph.heightGradFn, 'g4_eval_material_height_grad');
  assert.doesNotMatch(dagMat.fieldGraph.wgsl, /\b(fwidth|dpdx|dpdy)\b/, 'WGSL field graph must NOT insert fwidth/dpdx/dpdy');
  assert.doesNotMatch(dagMat.fieldGraph.glsl, /\b(fwidth|dFdx|dFdy)\b/, 'GLSL field graph must NOT insert fwidth/dFdx/dFdy');
  assert.match(dagMat.fieldGraph.wgsl, /\bdpPos\s*:\s*vec3<f32>/, 'WGSL G4FieldInput must receive dpPos');
  assert.match(dagMat.fieldGraph.glsl, /\bvec3\s+dpPos\s*;/, 'GLSL G4FieldInput must receive dpPos');

  // Verify band-limited height gradient shrinks smoothly with distance (finite diff on CPU)
  const gradMag = (dp) => {
    const e = 1e-4;
    const p = [1.3, 0.7, -0.9];
    const h = (dx, dy, dz) => dagMat.fieldGraph.cpu({ pos: [p[0] + dx, p[1] + dy, p[2] + dz], dpPos: [dp, dp, dp] }).height;
    const gx = (h(e, 0, 0) - h(-e, 0, 0)) / (2 * e);
    const gy = (h(0, e, 0) - h(0, -e, 0)) / (2 * e);
    const gz = (h(0, 0, e) - h(0, 0, -e)) / (2 * e);
    return Math.hypot(gx, gy, gz);
  };
  const gNear = gradMag(0);
  const gMid = gradMag(0.06);
  const gFar = gradMag(0.5);
  assert.ok(gNear > 0.1, `near height gradient should be significant, got ${gNear}`);
  assert.ok(gMid < gNear, `mid-distance gradient (${gMid}) should attenuate below near (${gNear})`);
  assert.ok(gFar < 1e-5, `far height gradient (${gFar}) should calm down to ~0`);

  // 2. Control-flow Loop material (fwidth inside loops would be illegal in WGSL!)
  const loopRaw = defineMaterial(({ pos, Var, Loop, noise3D, mix, color }) => {
    const acc = Var(0);
    const nrm = Var(0);
    const amp = Var(0.5);
    const p = Var(pos.mul(4));
    Loop(5, () => {
      acc.addAssign(noise3D(p).mul(amp));
      nrm.addAssign(amp);
      p.mulAssign(2.0);
      amp.mulAssign(0.5);
    });
    const val = acc.div(nrm);
    return {
      color: mix(color('#182430'), color('#d0dce8'), val),
      roughness: 0.25,
      height: val.mul(0.22),
    };
  }, { id: 'bl-loop-raw' });

  const loopBl = defineMaterial(({ pos, Var, Loop, noise3D, mix, color }) => {
    const acc = Var(0);
    const nrm = Var(0);
    const amp = Var(0.5);
    const p = Var(pos.mul(4));
    Loop(5, () => {
      acc.addAssign(noise3D(p).mul(amp));
      nrm.addAssign(amp);
      p.mulAssign(2.0);
      amp.mulAssign(0.5);
    });
    const val = acc.div(nrm);
    return {
      color: mix(color('#182430'), color('#d0dce8'), val),
      roughness: 0.25,
      height: val.mul(0.22),
    };
  }, { id: 'bl-loop-on', bandLimit: true });

  assert.doesNotMatch(loopBl.fieldGraph.wgsl, /\b(fwidth|dpdx|dpdy)\b/, 'Control-flow loop WGSL must NOT emit fwidth/dpdx/dpdy');
  assert.doesNotMatch(loopBl.fieldGraph.glsl, /\b(fwidth|dFdx|dFdy)\b/, 'Control-flow loop GLSL must NOT emit fwidth/dFdx/dFdy');

  // Close-up loop matches raw loop
  const lpNearRaw = loopRaw.fieldGraph.cpu({ pos: [1.2, 0.4, -0.8] });
  const lpNearBl = loopBl.fieldGraph.cpu({ pos: [1.2, 0.4, -0.8], dpPos: [0, 0, 0] });
  assert.ok(Math.abs(lpNearRaw.color[0] - lpNearBl.color[0]) < 1e-6, 'Loop close-up must match raw');
  assert.ok(Math.abs(lpNearRaw.roughness - lpNearBl.roughness) < 1e-6, 'Loop close-up roughness must match raw');

  // Far loop calms down with preserved mean & increases roughness for lost bump
  const lpNearStats = sampleMeanAndStd((x, y, z) => loopBl.fieldGraph.cpu({ pos: [x, y, z], dpPos: [0, 0, 0] }).color[0], 1000, 77);
  const lpFarStats = sampleMeanAndStd((x, y, z) => loopBl.fieldGraph.cpu({ pos: [x, y, z], dpPos: [0.6, 0.6, 0.6] }).color[0], 200, 88);
  assert.ok(lpFarStats.std < 1e-5, `Far loop colour must calm down (std=${lpFarStats.std})`);
  assert.ok(Math.abs(lpFarStats.mean - lpNearStats.mean) < 0.03, `Far loop mean (${lpFarStats.mean}) must match near (${lpNearStats.mean})`);

  const lpFarSample = loopBl.fieldGraph.cpu({ pos: [1.2, 0.4, -0.8], dpPos: [0.6, 0.6, 0.6] });
  assert.ok(lpFarSample.roughness > lpNearBl.roughness + 0.01, `Loop lost bump must increase roughness (near=${lpNearBl.roughness}, far=${lpFarSample.roughness})`);
});

test('5.1: Lost bump detail increases roughness with distance while bump-less materials stay unchanged', () => {
  const bumpy = defineMaterial(({ pos, fbm, ridged }) => ({
    color: [0.5, 0.5, 0.5],
    roughness: 0.2,
    height: fbm(pos.mul(25), 4).mul(0.08).add(ridged(pos.mul(12), 3).mul(0.06)),
  }), { id: 'bl-bumpy', bandLimit: true });

  const flat = defineMaterial(({ pos, fbm, mix, color }) => ({
    color: mix(color('#303030'), color('#c0c0c0'), fbm(pos.mul(25), 4)),
    roughness: 0.2,
  }), { id: 'bl-flat', bandLimit: true });

  const rNear = bumpy.fieldGraph.cpu({ pos: [1, 2, 3], dpPos: [0, 0, 0] }).roughness;
  const rMid = bumpy.fieldGraph.cpu({ pos: [1, 2, 3], dpPos: [0.02, 0.02, 0.02] }).roughness;
  const rFar = bumpy.fieldGraph.cpu({ pos: [1, 2, 3], dpPos: [0.5, 0.5, 0.5] }).roughness;

  assert.equal(rNear, 0.2, 'Close-up roughness must be exact authored value');
  assert.ok(rMid > rNear, `Mid-distance roughness (${rMid}) must exceed close-up (${rNear})`);
  assert.ok(rFar > rMid, `Far roughness (${rFar}) must exceed mid-distance (${rMid})`);
  assert.ok(rFar <= 0.98, `Roughness must stay <= 0.98, got ${rFar}`);

  const flatNear = flat.fieldGraph.cpu({ pos: [1, 2, 3], dpPos: [0, 0, 0] }).roughness;
  const flatFar = flat.fieldGraph.cpu({ pos: [1, 2, 3], dpPos: [0.5, 0.5, 0.5] }).roughness;
  assert.equal(flatNear, 0.2);
  assert.equal(flatFar, 0.2, 'Bump-less material must not add roughness when only colour is band-limited');
});

test('5.1: WebGPU PBR, Meshlet Forward/VisBuffer, and WebGL 2 glFieldFs measure footprint once at top of shader and obey slot limits', async () => {
  const matAll = defineMaterial(({ pos, uv, localPos, fbm, checker, noise3D, mix, color }) => {
    const a = fbm(pos.mul(8), 3);
    const b = checker(uv.mul(12));
    const c = noise3D(localPos.mul(6));
    return {
      color: mix(color('#262626'), color('#d6d6d6'), a.mul(0.4).add(b.mul(0.3)).add(c.mul(0.3))),
      roughness: 0.25,
      height: a.mul(0.08),
    };
  }, { id: 'bl-all-coords', bandLimit: true });

  // 1. WebGPU custom PBR shader (`extra-shaders.mjs`)
  const pbrWgsl = buildCustomFieldPbrWgsl(matAll.fieldGraph.wgsl, 'mesh', {
    heightGradFn: matAll.fieldGraph.heightGradFn,
  });
  assert.match(pbrWgsl, /let dx=dpdx\(i\.worldPos\);let dy=dpdy\(i\.worldPos\);let ux=dpdx\(i\.uv\);let uy=dpdy\(i\.uv\);/);
  assert.match(pbrWgsl, /let dlx=dpdx\(i\.localPos\);let dly=dpdy\(i\.localPos\);/);
  assert.match(pbrWgsl, /sqrt\(dx\*dx\+dy\*dy\)/);
  assert.match(pbrWgsl, /sqrt\(ux\*ux\+uy\*uy\)/);
  assert.match(pbrWgsl, /sqrt\(dlx\*dlx\+dly\*dly\)/);
  const fieldFnSection = pbrWgsl.slice(pbrWgsl.indexOf('fn g4_eval_material('), pbrWgsl.indexOf('fn evalCfCore('));
  assert.doesNotMatch(fieldFnSection, /\b(fwidth|dpdx|dpdy)\b/, 'No derivatives inside g4_eval_material or height_grad');

  // 2. WebGPU VisBuffer field resolve WGSL
  const visWgsl = buildVisBufferFieldResolveWgsl(matAll.fieldGraph.wgsl, true, false, { graph: matAll.fieldGraph });
  assert.match(visWgsl, /sqrt\(dx\*dx\+dy\*dy\)/);
  assert.match(visWgsl, /sqrt\(ux\*ux\+uy\*uy\)/);

  // 3. WebGL 2 `glFieldFs`
  const glFs = glFieldFs(matAll.fieldGraph.glsl, []);
  assert.match(glFs, /vec3 g4_dx=dFdx\(wp\),g4_dy=dFdy\(wp\);/);
  assert.match(glFs, /vec2 g4_ux=dFdx\(uv0\),g4_uy=dFdy\(uv0\);/);
  assert.match(glFs, /vec3 g4_lx=dFdx\(lpos\),g4_ly=dFdy\(lpos\);/);
  assert.match(glFs, /sqrt\(g4_dx\*g4_dx\+g4_dy\*g4_dy\)/);
  assert.match(glFs, /sqrt\(g4_ux\*g4_ux\+g4_uy\*g4_uy\)/);
  assert.match(glFs, /sqrt\(g4_lx\*g4_lx\+g4_ly\*g4_ly\)/);
  const glFieldBody = glFs.slice(0, glFs.indexOf('void main()'));
  assert.doesNotMatch(glFieldBody, /\b(fwidth|dFdx|dFdy)\b/, 'GLSL field graph must not contain derivatives');

  // 4. WebGPU renderer + meshlet runtime under fake-gpu (verifies pipeline compilation & strict 16/8/12 slot limits)
  install();
  const capturedWgsl = [];
  const r = new WebGpuCinemaRenderer({ msaa: 1, shadows: false, ssao: false, ssr: false, taa: false });
  await r.init(canvas(128, 96));
  const origCsm = r.device.createShaderModule.bind(r.device);
  r.device.createShaderModule = (desc) => {
    if (desc?.code) capturedWgsl.push(desc.code);
    return origCsm(desc);
  };
  const sc = createScene({});
  sc.add('floor', geom.plane(10, 10), matAll);
  await r.setScene(sc);
  r.render({ eye: [0, 3, 6], target: [0, 0, 0], fovDeg: 45 }, 0, { force: true });

  const asset = buildMeshletHierarchy(geom.sphere(1, 20, 14), { forceJs: true });
  const rt = attachMeshletRuntime(r, {
    id: 'bl-meshlet',
    assets: [asset],
    instances: [{ pos: [0, 0, 0] }],
    materials: [matAll],
    visBuffer: false,
  });
  await new Promise((res) => setTimeout(res, 20));
  r.render({ eye: [0, 3, 6], target: [0, 0, 0], fovDeg: 45 }, 0, { force: true });

  assert.deepEqual(log.errors, [], `fake-gpu reported WebGPU 1.0 errors: ${JSON.stringify(log.errors)}`);
  assert.ok(capturedWgsl.some((c) => c.includes('g4_bl_fade') && c.includes('evalCfCore')), 'WebGPU PBR field shader must compile with bandLimit');
  assert.ok(capturedWgsl.some((c) => c.includes('g4_bl_fade') && c.includes('evalMeshletShade')), 'Meshlet forward field shader must compile with bandLimit');

  // 5. Displaced vertex pass WGSL (`buildDisplacedVertexWgsl`) combined with `bandLimit: true`
  const dispBl = defineMaterial(({ pos, uv, localPos, fbm, checker, noise3D }) => ({
    positionOffset: [0, fbm(pos.mul(2), 3).mul(0.2), 0],
    color: [fbm(pos.mul(12), 3), checker(uv.mul(10)), noise3D(localPos.mul(8))],
    roughness: 0.3,
    height: fbm(pos.mul(20), 4).mul(0.05),
  }), { id: 'bl-displaced', bandLimit: true });
  const dispPbrWgsl = buildDisplacedVertexWgsl(dispBl, { pass: 'pbr' });
  const dispShadowWgsl = buildDisplacedVertexWgsl(dispBl, { pass: 'shadow' });
  const dispDepthWgsl = buildDisplacedVertexWgsl(dispBl, { pass: 'depth' });
  assert.match(dispPbrWgsl, /let g4_dx = dpdx\(in\.worldPos\);/);
  assert.match(dispPbrWgsl, /let g4_ux = dpdx\(in\.uv\);/);
  assert.match(dispPbrWgsl, /sqrt\(g4_dx \* g4_dx \+ g4_dy \* g4_dy\)/);
  assert.match(dispPbrWgsl, /sqrt\(g4_ux \* g4_ux \+ g4_uy \* g4_uy\)/);

  // 6. Optional live Naga WGSL + GLSL ES 3.00 validation when bridge is present
  const here = dirname(fileURLToPath(import.meta.url));
  const loaderPath = [
    resolve(here, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs'),
    resolve(here, '../../../gelatin-three-bridge/src/glsl-bridge-loader.mjs'),
  ].find((p) => existsSync(p));
  if (loaderPath) {
    const { validateWgsl, compileGlslToWgsl } = await import(`file://${loaderPath.replace(/\\/g, '/')}`);
    for (const [label, wgsl] of [
      ['PBR mesh', pbrWgsl],
      ['VisBuffer', visWgsl],
      ['Meshlet fwd', capturedWgsl.find((c) => c.includes('evalMeshletShade'))],
      ['Displaced PBR', dispPbrWgsl],
      ['Displaced shadow', dispShadowWgsl],
      ['Displaced depth', dispDepthWgsl],
    ]) {
      const res = await validateWgsl(wgsl);
      assert.equal(res.ok, true, `Naga rejected ${label}: ${res.error}`);
    }
    if (typeof compileGlslToWgsl === 'function') {
      const glStub = '#version 300 es\nprecision highp float;\nuniform vec4 E[16]; uniform vec4 M[23]; uniform vec4 RTE; uniform int A;\nfloat g4_fCr=-1.,g4_fSp=-1.,g4_fSs=-1.,g4_fShR=.5,g4_fCcIor=-1.,g4_fTh=-1.; vec3 g4_fShC=vec3(0.),g4_fCcN=vec3(0.); bool g4_fShOn=false,g4_fCcNOn=false;\nin vec3 wp, wn, lpos; in vec2 uv0, uv1; in vec4 at, vc, wt; out vec4 fc;\n#define TIME E[0].w\nvec3 vDir(vec3 p){return normalize(E[0].xyz-p);}\nbool hasVertexIrradiance(){return false;}\nvec3 aov(vec3 a,vec3 n,float r,float c,float o){return a;}\nvec4 show(vec3 c,float a){return vec4(c,a);}\nvec3 surface(vec3 G,vec3 N,vec3 al,float rg,float mt,float cc,float ao,vec3 em,vec3 vT,vec3 vB,bool hasVT){return al+em;}\n';
      const vGlsl = '#version 300 es\nlayout(location=0) in vec3 aPos;\nvoid main(){ gl_Position = vec4(aPos, 1.0); }';
      const gRes = await compileGlslToWgsl({ vertexGlsl: vGlsl, fragmentGlsl: glStub + glFs });
      assert.equal(gRes.ok, true, `Naga rejected WebGL 2 glFieldFs: ${gRes.error}`);
    }
  }
  rt.dispose();
  r.dispose();
});

test('5.1: Software renderer end-to-end — near vs far average colour preserved, far aliasing calmed, close-up unchanged, far roughness increases', () => {
  const mkChecker = (bandLimit) => defineMaterial(({ pos, checker, mix, color }) => ({
    color: mix(color('#1a1a1a'), color('#e6e6e6'), checker(pos.mul(20))),
    roughness: 0.5,
  }), { id: `sw_chk_${bandLimit}`, bandLimit });

  const mkFbmBump = (bandLimit) => defineMaterial(({ pos, fbm, mix, color }) => {
    const n = fbm(pos.mul(18), 4);
    return {
      color: mix(color('#26323c'), color('#cfd8e0'), n),
      roughness: 0.22,
      height: n.mul(0.14),
    };
  }, { id: `sw_fbm_${bandLimit}`, bandLimit });

  const floorMesh = geom.plane(40, 40, 2, 2);
  const nearCam = { eye: [0.03, 0.16, 0.03], target: [0.03, 0, 0.0301], up: [0, 0, -1], fovDeg: 45, near: 0.05, far: 500 };
  const farCam = { eye: [0.03, 36.0, 0.03], target: [0.03, 0, 0.0301], up: [0, 0, -1], fovDeg: 45, near: 0.5, far: 500 };

  // 1. Checker: near vs far average colour is the same & far shimmer collapses
  const scChkBl = createScene({});
  scChkBl.add('plane', floorMesh, mkChecker(true), { pickId: 10 });
  const scChkRaw = createScene({});
  scChkRaw.add('plane', floorMesh, mkChecker(false), { pickId: 10 });

  const chkNearBl = renderSoftware(scChkBl, nearCam, { width: 96, height: 96, aov: 'albedo' });
  const chkNearRaw = renderSoftware(scChkRaw, nearCam, { width: 96, height: 96, aov: 'albedo' });
  const chkFarBl = renderSoftware(scChkBl, farCam, { width: 96, height: 96, aov: 'albedo' });
  const chkFarRaw = renderSoftware(scChkRaw, farCam, { width: 96, height: 96, aov: 'albedo' });

  const sChkNearBl = surfaceStats(chkNearBl, 10);
  const sChkFarBl = surfaceStats(chkFarBl, 10);
  const sChkFarRaw = surfaceStats(chkFarRaw, 10);

  assert.ok(sChkNearBl.count > 4000 && sChkFarBl.count > 1000, 'Plane must cover many pixels near and far');
  // Close-up unchanged (allowing only thin 1px anti-aliased edges on checker borders)
  let nearDiffSum = 0;
  let nearCount = 0;
  for (let i = 0; i < chkNearBl.pickIds.length; i++) {
    if (chkNearBl.pickIds[i] !== 10) continue;
    nearDiffSum += Math.abs(chkNearBl.rgba[i * 4] - chkNearRaw.rgba[i * 4]) / 255;
    nearCount++;
  }
  assert.ok(nearDiffSum / nearCount < 0.05, `Close-up checker must stay essentially unchanged, mean pixel diff=${(nearDiffSum / nearCount).toFixed(4)}`);
  // Near vs far average colour preserved
  assert.ok(
    Math.abs(sChkFarBl.meanL - sChkNearBl.meanL) < 0.04,
    `Checker mean luminance must stay constant near (${sChkNearBl.meanL.toFixed(4)}) vs far (${sChkFarBl.meanL.toFixed(4)})`
  );
  // Far aliasing dramatically calmed vs raw
  assert.ok(
    sChkFarBl.stdL < sChkFarRaw.stdL * 0.2,
    `Far band-limited checker std (${sChkFarBl.stdL.toFixed(4)}) must be much calmer than raw (${sChkFarRaw.stdL.toFixed(4)})`
  );

  // 2. FBM + bump: close-up bit-identical, near/far average colour preserved, far roughness strictly increases
  const scFbmBl = createScene({});
  scFbmBl.add('plane', floorMesh, mkFbmBump(true), { pickId: 11 });
  const scFbmRaw = createScene({});
  scFbmRaw.add('plane', floorMesh, mkFbmBump(false), { pickId: 11 });

  const fbmNearBl = renderSoftware(scFbmBl, nearCam, { width: 96, height: 96, aov: 'albedo' });
  const fbmNearRaw = renderSoftware(scFbmRaw, nearCam, { width: 96, height: 96, aov: 'albedo' });
  const fbmFarBl = renderSoftware(scFbmBl, farCam, { width: 96, height: 96, aov: 'albedo' });
  const fbmFarRaw = renderSoftware(scFbmRaw, farCam, { width: 96, height: 96, aov: 'albedo' });

  let maxNearDiff = 0;
  for (let i = 0; i < fbmNearBl.pickIds.length; i++) {
    if (fbmNearBl.pickIds[i] !== 11) continue;
    maxNearDiff = Math.max(maxNearDiff, Math.abs(fbmNearBl.rgba[i * 4] - fbmNearRaw.rgba[i * 4]));
  }
  assert.ok(maxNearDiff <= 2, `Close-up FBM albedo must not change (max channel diff=${maxNearDiff}/255)`);

  const sFbmNearBl = surfaceStats(fbmNearBl, 11);
  const sFbmFarBl = surfaceStats(fbmFarBl, 11);
  const sFbmFarRaw = surfaceStats(fbmFarRaw, 11);
  assert.ok(
    Math.abs(sFbmFarBl.meanL - sFbmNearBl.meanL) < 0.035,
    `FBM mean luminance must stay constant near (${sFbmNearBl.meanL.toFixed(4)}) vs far (${sFbmFarBl.meanL.toFixed(4)})`
  );
  assert.ok(
    sFbmFarBl.stdL < sFbmFarRaw.stdL * 0.25,
    `Far band-limited FBM std (${sFbmFarBl.stdL.toFixed(4)}) must be much calmer than raw (${sFbmFarRaw.stdL.toFixed(4)})`
  );

  // Roughness AOV: far roughness increases due to lost bump detail, while close-up roughness stays ~0.22
  const rNearBl = roughnessAovMean(renderSoftware(scFbmBl, nearCam, { width: 96, height: 96, aov: 'roughness' }), 11);
  const rFarBl = roughnessAovMean(renderSoftware(scFbmBl, farCam, { width: 96, height: 96, aov: 'roughness' }), 11);
  assert.ok(Math.abs(rNearBl - 0.22) < 0.015, `Close-up roughness AOV should stay ~0.22, got ${rNearBl.toFixed(4)}`);
  assert.ok(rFarBl > rNearBl + 0.08, `Far roughness AOV (${rFarBl.toFixed(4)}) must exceed close-up (${rNearBl.toFixed(4)}) due to lost bump`);

  // 3. UV and localPos band-limiting in renderSoftware too
  const uvChkBl = defineMaterial(({ uv, checker, mix, color }) => ({
    color: mix(color('#202020'), color('#e0e0e0'), checker(uv.mul(800))),
    roughness: 0.5,
  }), { id: 'sw_uv_chk', bandLimit: true });
  const lpNoiseBl = defineMaterial(({ localPos, fbm, mix, color }) => ({
    color: mix(color('#253038'), color('#d5e0e8'), fbm(localPos.mul(16), 4)),
    roughness: 0.5,
  }), { id: 'sw_lp_fbm', bandLimit: true });
  const nearMidCam = { eye: [0.03, 0.5, 0.03], target: [0.03, 0, 0.0301], up: [0, 0, -1], fovDeg: 45, near: 0.05, far: 500 };
  for (const [label, mat, pid] of [['uv checker', uvChkBl, 12], ['localPos fbm', lpNoiseBl, 13]]) {
    const sc = createScene({});
    sc.add('p', floorMesh, mat, { pickId: pid });
    const sNear = surfaceStats(renderSoftware(sc, nearMidCam, { width: 80, height: 80, aov: 'albedo' }), pid);
    const sFar = surfaceStats(renderSoftware(sc, farCam, { width: 80, height: 80, aov: 'albedo' }), pid);
    assert.ok(Math.abs(sFar.meanL - sNear.meanL) < 0.035, `${label}: near (${sNear.meanL.toFixed(4)}) vs far (${sFar.meanL.toFixed(4)}) mean luminance must match`);
    assert.ok(sFar.stdL < sNear.stdL * 0.25, `${label}: far std (${sFar.stdL.toFixed(4)}) must calm down vs near (${sNear.stdL.toFixed(4)})`);
  }
});
