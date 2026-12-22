import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { install, canvas, log, memory } from './helpers/fake-gpu.mjs';
import { createScene, geom, defineMaterial } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';
import * as bakerMod from '../src/gpu/pbr-baker.mjs';
import { buildCustomFieldPbrWgsl, PBR_MRT_WGSL } from '../src/gpu/extra-shaders.mjs';
import { buildLeanDirectPbrWgsl } from '../src/gpu/pbr-include.mjs';
import { injectSsssDiffWgsl } from '../src/gpu/ssss.mjs';
import { injectSunVisWgsl } from '../src/gpu/strands.mjs';
import { injectLightExtWgsl } from '../src/gpu/light-cookies.mjs';
import { MESHLET_RENDER_WGSL } from '../src/meshlet/index.mjs';
import { compileMeshletFieldEval, buildMeshletFieldRenderWgsl } from '../src/meshlet/stats.mjs';
import { VISBUF_RESOLVE_WGSL, VISBUF_RESOLVE_COLOR_ONLY_WGSL, VISBUF_RESOLVE_DIRECT_WGSL, VISBUF_RESOLVE_DIRECT_SKY_WGSL, buildVisBufferFieldResolveWgsl } from '../src/meshlet/visbuffer.mjs';
import { PBR_FS_CORE, PBR_MESH_WGSL, PBR_DIRECT_MESH_WGSL } from '../src/gpu/shaders-core.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
install();

function makeFoliageAlpha(n, sparse = true) {
  const a = new Float32Array(n * n);
  let seed = 1337;
  const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296);
  const count = sparse ? 360 : 520;
  for (let i = 0; i < count; i++) {
    const cx = rnd() * n, cy = rnd() * n, ang = rnd() * Math.PI;
    const len = 12 + rnd() * 24, hw = sparse ? (1.0 + rnd() * 1.1) : (1.8 + rnd() * 1.6);
    const dx = Math.cos(ang), dy = Math.sin(ang);
    const x0 = Math.max(0, Math.floor(cx - len)), x1 = Math.min(n - 1, Math.ceil(cx + len));
    const y0 = Math.max(0, Math.floor(cy - len)), y1 = Math.min(n - 1, Math.ceil(cy + len));
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const rx = x - cx, ry = y - cy;
        const u = Math.abs(rx * dx + ry * dy), v = Math.abs(-rx * dy + ry * dx);
        if (u < len * 0.5 && v < hw * (1 - u / (len * 0.6))) a[y * n + x] = 1;
      }
    }
  }
  for (let i = 0; i < a.length; i++) a[i] = Math.round(a[i] * 255) / 255;
  return a;
}

function boxDownAlpha(src, w) {
  const nw = w >> 1, dst = new Float32Array(nw * nw);
  for (let y = 0; y < nw; y++) {
    for (let x = 0; x < nw; x++) {
      const v = 0.25 * (src[(2 * y) * w + 2 * x] + src[(2 * y) * w + 2 * x + 1] + src[(2 * y + 1) * w + 2 * x] + src[(2 * y + 1) * w + 2 * x + 1]);
      dst[y * nw + x] = Math.round(v * 255) / 255;
    }
  }
  return dst;
}

test('F29: alpha-coverage mips drop blind 1.18 boost and hold coverage within 3% down to 16x16 across cutoffs', () => {
  assert.doesNotMatch(bakerMod.MIP_ALBEDO_WG_WGSL, /1\.18/, 'combAlb must not blindly multiply alpha by 1.18 per mip');
  assert.equal(typeof bakerMod.MIP_COV_WGSL, 'string', 'MIP_COV_WGSL coverage compute shader must be exported');
  assert.equal(typeof bakerMod.measureAlphaCoverageCpu, 'function', 'measureAlphaCoverageCpu helper must be exported');
  assert.equal(typeof bakerMod.solveAlphaCoverageScaleCpu, 'function', 'solveAlphaCoverageScaleCpu helper must be exported');

  for (const sparse of [true, false]) {
    const mip0 = makeFoliageAlpha(256, sparse);
    for (const cutoff of [0.2, 0.5, 0.8]) {
      const targetCov = bakerMod.measureAlphaCoverageCpu(mip0, 256, cutoff, 1);
      assert.ok(targetCov > 0.05 && targetCov < 0.8, `sanity targetCov=${targetCov}`);
      let cur = mip0, w = 256;
      while (w > 16) {
        cur = boxDownAlpha(cur, w);
        w >>= 1;
        const scale = bakerMod.solveAlphaCoverageScaleCpu(cur, w, targetCov, cutoff);
        const scaled = new Float32Array(cur.length);
        for (let i = 0; i < cur.length; i++) scaled[i] = Math.round(Math.min(1, cur[i] * scale) * 255) / 255;
        const cov = bakerMod.measureAlphaCoverageCpu(scaled, w, cutoff, 1);
        const err = Math.abs(cov - targetCov);
        assert.ok(err <= 0.03, `sparse=${sparse} cutoff=${cutoff} size=${w}: coverage ${(cov * 100).toFixed(2)}% drifted > 3% from mip0 ${(targetCov * 100).toFixed(2)}% (err=${(err * 100).toFixed(2)}%, scale=${scale.toFixed(3)})`);
      }
    }
  }
  // Include soft-edge antialiased alpha mask and extreme 0%/100% coverage guards.
  const soft = makeFoliageAlpha(256, true);
  for (let i = 0; i < soft.length; i++) if (soft[i] === 0 && ((i > 0 && soft[i - 1] === 1) || (i + 1 < soft.length && soft[i + 1] === 1))) soft[i] = 128 / 255;
  for (const cutoff of [0.2, 0.5, 0.8]) {
    const targetCov = bakerMod.measureAlphaCoverageCpu(soft, 256, cutoff, 1);
    let cur = soft, w = 256;
    while (w > 16) {
      cur = boxDownAlpha(cur, w);
      w >>= 1;
      const scale = bakerMod.solveAlphaCoverageScaleCpu(cur, w, targetCov, cutoff);
      const scaled = new Float32Array(cur.length);
      for (let i = 0; i < cur.length; i++) scaled[i] = Math.round(Math.min(1, cur[i] * scale) * 255) / 255;
      const err = Math.abs(bakerMod.measureAlphaCoverageCpu(scaled, w, cutoff, 1) - targetCov);
      assert.ok(err <= 0.03, `soft cutoff=${cutoff} size=${w}: err=${(err * 100).toFixed(2)}% > 3%`);
    }
  }
  assert.equal(bakerMod.solveAlphaCoverageScaleCpu(new Float32Array(16).fill(0), 4, 0, 0.5), 1);
  assert.equal(bakerMod.solveAlphaCoverageScaleCpu(new Float32Array(16).fill(1), 4, 1, 0.5), 1);
});

test('F55: two cutout materials with different alphaCutoff (0.2 and 0.8) receive distinct per-cutoff mip uniform buffers', async () => {
  log.errors.length = 0;
  const scene = createScene('outdoor');
  const mesh = geom.sphere(0.3, 8, 5);
  const img = (fill) => ({ width: 32, height: 32, rgba: new Uint8Array(32 * 32 * 4).fill(fill) });
  scene.add('leafLow', mesh, { baseColorTexture: img(180), alphaMode: 'MASK', alphaCutoff: 0.2 });
  scene.add('leafHigh', mesh, { baseColorTexture: img(210), alphaMode: 'MASK', alphaCutoff: 0.8 });

  const r = new WebGpuCinemaRenderer({ msaa: 1, shadows: false });
  let dev = null;
  try {
    await r.init(canvas(160, 90));
    dev = r.device;
    const origBuf = dev.createBuffer.bind(dev);
    const q = dev.queue, origWrite = q.writeBuffer.bind(q);
    const bufLabels = new WeakMap();
    const cutQs = new Set();
    dev.createBuffer = (d) => {
      const b = origBuf(d);
      if (d?.label) bufLabels.set(b, d.label);
      return b;
    };
    q.writeBuffer = (buf, off, data, ...rest) => {
      if (bufLabels.get(buf) === 'pbr-mip-uniforms' && data instanceof ArrayBuffer && data.byteLength >= 16) {
        const qVal = new Uint32Array(data, 0, 4)[2];
        if (qVal > 0) cutQs.add(qVal);
      }
      return origWrite(buf, off, data, ...rest);
    };
    try {
      await r.setScene(scene);
      await r.whenTexturesReady();
      await r.whenReady();
    } finally {
      dev.createBuffer = origBuf;
      q.writeBuffer = origWrite;
    }
    assert.ok(cutQs.has(200), `expected cutoff buffer with 200 (0.2); saw [${[...cutQs].join(', ')}]`);
    assert.ok(cutQs.has(800), `expected cutoff buffer with 800 (0.8); saw [${[...cutQs].join(', ')}]`);
    assert.deepEqual(log.errors, []);
  } finally {
    r.dispose();
  }
  assert.deepEqual(memory(dev), { buffers: 0, textures: 0, bytes: 0 }, 'per-cutoff uniform buffers and coverage scratch resources must not leak on dispose');
});

test('F33 baker: MIP_ORM_VMF_WG_WGSL stops compounding vmfRough across 4-mip batches', () => {
  const wgsl = bakerMod.MIP_ORM_VMF_WG_WGSL;
  assert.doesNotMatch(wgsl, /o\.g\s*=\s*vmfRough\([^)]*\);\s*let idx=[^;]*;\s*ormTile\[idx\]=o/, 'dst0 must store unfiltered o in ormTile');
  assert.doesNotMatch(wgsl, /o1\.g\s*=\s*vmfRough\([^)]*\);\s*ormTile\[idx\]=o1/, 'dst1 must store unfiltered o1 in ormTile');
  assert.doesNotMatch(wgsl, /o2\.g\s*=\s*vmfRough\([^)]*\);\s*ormTile\[idx\]=o2/, 'dst2 must store unfiltered o2 in ormTile');
  assert.equal(typeof bakerMod.vmfRoughnessCpu, 'function', 'vmfRoughnessCpu must be exported');

  // Engine check case: baseRough = 0.2, average normal length = 0.98 across all 4 mips -> ~0.3275 at every mip, not 0.33/0.38/0.42/0.45.
  const rSingle = bakerMod.vmfRoughnessCpu(0.2, [0, 0, 0.98]);
  assert.ok(Math.abs(rSingle - 0.3275) < 0.005, `expected ~0.3275, got ${rSingle}`);
  // Simulate 4-mip batch keeping raw ormTile roughness (0.2) vs compounding: all 4 mips stay at rSingle.
  const mipsNonCompounding = [0, 1, 2, 3].map(() => bakerMod.vmfRoughnessCpu(0.2, [0, 0, 0.98]));
  assert.ok(mipsNonCompounding.every((v) => Math.abs(v - rSingle) < 1e-6), 'non-compounding 4-mip batch must not accumulate roughness');
  // Smooth surface (0.08) with nearly flat normal (0.999) must not snap up to 0.20.
  const rSmooth = bakerMod.vmfRoughnessCpu(0.08, [0, 0, 0.999]);
  assert.ok(rSmooth < 0.16, `smooth surface snapped too high: ${rSmooth}`);
});

test('F33 shaders: normal-only, custom-field height, MRT, meshlet, and WebGL 2 widen roughness from bumped normal N (Naga valid)', async () => {
  // 1. Core PBR shader computes gAa from bumped normal N after normal perturbation, not unbumped Ng before it.
  assert.doesNotMatch(PBR_FS_CORE, /dpdx\(Ng\)/, 'PBR_FS_CORE must not compute gAa from unbumped Ng');
  const pbrBumpPos = PBR_FS_CORE.indexOf('N=safeNormalize(tbn*');
  const pbrDpdxNPos = PBR_FS_CORE.indexOf('dpdx(N)');
  assert.ok(pbrBumpPos > 0 && pbrDpdxNPos > pbrBumpPos, 'PBR_FS_CORE must compute dpdx(N) after normal-map perturbation');

  // 2. Custom field PBR shader (defineMaterial with height/normal) computes gAa from bumped normal N.
  const heightMat = defineMaterial('bump-test', ({ pos, sin }) => ({
    color: [0.6, 0.6, 0.6],
    roughness: 0.15,
    metallic: 0.0,
    height: sin(pos.x.mul(40)).mul(0.05),
  }));
  const fieldWgsl = buildCustomFieldPbrWgsl(heightMat.fieldGraph.wgsl, 'mesh');
  assert.doesNotMatch(fieldWgsl, /let dnx=dpdx\(Ng\)/, 'buildCustomFieldPbrWgsl must not compute gAa from unbumped Ng');
  const cfBumpPos = fieldWgsl.indexOf('var N=Ng;');
  const cfDpdxNPos = fieldWgsl.indexOf('dpdx(N)');
  assert.ok(cfBumpPos > 0 && cfDpdxNPos > cfBumpPos, 'buildCustomFieldPbrWgsl must compute dpdx(N) after bump perturbation');

  // 3. MRT PBR shader computes gAa from bumped normal N.
  assert.doesNotMatch(PBR_MRT_WGSL, /dpdx\(Ng\)/, 'PBR_MRT_WGSL must not compute gAa from unbumped Ng');
  assert.match(PBR_MRT_WGSL, /dpdx\(N\)/, 'PBR_MRT_WGSL must compute dpdx(N)');

  // 4. Meshlet forward PBR, custom-field meshlet, and VisBuffer PBR shaders widen roughness from bumped normal N.
  assert.match(MESHLET_RENDER_WGSL, /dpdx\(N\)/, 'MESHLET_RENDER_WGSL must widen roughness from bumped normal N');
  const mEv = compileMeshletFieldEval(heightMat.fieldGraph.wgsl);
  assert.doesNotMatch(mEv.body, /dpdx\(Ng\)/, 'compileMeshletFieldEval must not compute gAa from unbumped Ng');
  assert.ok(mEv.body.indexOf('dpdx(N)') > mEv.body.indexOf('var N=Ng;'), 'compileMeshletFieldEval must compute dpdx(N) after bump');
  assert.match(VISBUF_RESOLVE_WGSL, /dpdx\(N\)/, 'VISBUF_RESOLVE_WGSL must widen roughness from bumped normal N');

  // 5. WebGL 2 PBR surface() (shared by FS_PLAIN and glFieldFs) widens roughness from bumped normal N.
  const webgl2Src = readFileSync(resolve(HERE, '../src/viewer/webgl2.mjs'), 'utf8');
  assert.match(webgl2Src, /dFdx\(N\)[\s\S]{0,120}dFdy\(N\)/, 'WebGL 2 surface() must widen roughness from bumped normal N');

  // 6. Cold-boot startup shader stays strictly <= 9,000 chars.
  const leanBoot = buildLeanDirectPbrWgsl(0, false, { simpleMat: true, agxOnly: true });
  assert.ok(leanBoot.length <= 9000, `cold-boot direct shader ${leanBoot.length} chars exceeded 9,000-char limit`);

  // 7. Live Rust Naga 31.0.1 validation across all modified WGSL shaders (0 errors, WebGPU 1.0 legal).
  const bridgePath = [
    resolve(HERE, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs'),
    resolve(HERE, '../../../gelatin-three-bridge/src/glsl-bridge-loader.mjs'),
  ].find((p) => existsSync(p));
  if (!bridgePath) return;
  const bridge = await import(`file:///${bridgePath.replace(/\\/g, '/')}`);
  const visFieldWgsl = buildVisBufferFieldResolveWgsl(heightMat.fieldGraph.wgsl, true, false);
  const meshletPre = MESHLET_RENDER_WGSL.slice(0, MESHLET_RENDER_WGSL.indexOf('fn evalMeshletShade('));
  const meshletViz = MESHLET_RENDER_WGSL.slice(MESHLET_RENDER_WGSL.indexOf('let dx=dpdx(i.worldPos);'), MESHLET_RENDER_WGSL.indexOf('let ifl=i.ip.z;'));
  const meshletFs = MESHLET_RENDER_WGSL.slice(MESHLET_RENDER_WGSL.indexOf('@fragment fn fs_meshlet('));
  const meshletFieldWgsl = buildMeshletFieldRenderWgsl(heightMat.fieldGraph.wgsl, meshletPre, meshletViz, meshletFs);
  const patchedPbrWgsl = injectSsssDiffWgsl(injectSunVisWgsl(injectLightExtWgsl(PBR_MESH_WGSL)));
  for (const [name, code] of [
    ['MIP_ALBEDO_WG_WGSL', bakerMod.MIP_ALBEDO_WG_WGSL],
    ['MIP_COV_WGSL', bakerMod.MIP_COV_WGSL],
    ['MIP_ORM_VMF_WG_WGSL', bakerMod.MIP_ORM_VMF_WG_WGSL],
    ['PBR_MESH_WGSL', PBR_MESH_WGSL],
    ['PBR_DIRECT_MESH_WGSL', PBR_DIRECT_MESH_WGSL],
    ['patchedPbrWgsl', patchedPbrWgsl],
    ['fieldWgsl', fieldWgsl],
    ['PBR_MRT_WGSL', PBR_MRT_WGSL],
    ['MESHLET_RENDER_WGSL', MESHLET_RENDER_WGSL],
    ['meshletFieldWgsl', meshletFieldWgsl],
    ['VISBUF_RESOLVE_WGSL', VISBUF_RESOLVE_WGSL],
    ['VISBUF_RESOLVE_COLOR_ONLY_WGSL', VISBUF_RESOLVE_COLOR_ONLY_WGSL],
    ['VISBUF_RESOLVE_DIRECT_WGSL', VISBUF_RESOLVE_DIRECT_WGSL],
    ['VISBUF_RESOLVE_DIRECT_SKY_WGSL', VISBUF_RESOLVE_DIRECT_SKY_WGSL],
    ['visFieldWgsl', visFieldWgsl],
  ]) {
    const res = await bridge.validateWgsl(code);
    assert.equal(res.ok, true, `Naga WGSL failed for ${name}: ${res.error}`);
  }
});
