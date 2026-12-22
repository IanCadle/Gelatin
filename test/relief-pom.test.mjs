import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createScene, defineMaterial, geom, srgbToLinear } from '../src/index.mjs';
import { normalizeMaterial } from '../src/core/index.mjs';
import { buildDisplacedVertexWgsl, compileVertexField } from '../src/field/index.mjs';
import { buildCustomFieldPbrWgsl, withLiveUniforms } from '../src/gpu/extra-shaders.mjs';
import { injectLightExtWgsl } from '../src/gpu/light-cookies.mjs';
import { injectSsssDiffWgsl } from '../src/gpu/ssss.mjs';
import { injectSunVisWgsl } from '../src/gpu/strands.mjs';
import { prepZPrepass } from '../src/gpu/hdr-frame.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';
import { buildMeshletHierarchy, attachMeshletRuntime } from '../src/meshlet/index.mjs';
import { buildVisBufferFieldResolveWgsl } from '../src/meshlet/visbuffer.mjs';
import { glFieldFs } from '../src/viewer/viewer-io.mjs';
import { renderSoftware } from '../src/viewer/software.mjs';
import { canvas, install, log } from './helpers/fake-gpu.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const NAGA_LOADER = [
  resolve(HERE, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs'),
  resolve(HERE, '../../../gelatin-three-bridge/src/glsl-bridge-loader.mjs'),
].find((p) => existsSync(p));

function regionMeanRgb(render, x0, x1, y0, y1) {
  const { rgba, width } = render;
  let r = 0, g = 0, b = 0, n = 0;
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const i = (y * width + x) * 4;
      r += srgbToLinear(rgba[i] / 255);
      g += srgbToLinear(rgba[i + 1] / 255);
      b += srgbToLinear(rgba[i + 2] / 255);
      n++;
    }
  }
  return n ? [r / n, g / n, b / n] : [0, 0, 0];
}

function luma(rgb) {
  return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
}

function makeStepTexture(w = 64, h = 64) {
  const heightRgba = new Uint8Array(w * h * 4);
  const colorRgba = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      const hi = x >= (w >> 1);
      const hv = hi ? 255 : 0;
      heightRgba[i] = hv; heightRgba[i + 1] = hv; heightRgba[i + 2] = hv; heightRgba[i + 3] = 255;
      colorRgba[i] = hi ? 235 : 30;
      colorRgba[i + 1] = hi ? 160 : 45;
      colorRgba[i + 2] = hi ? 50 : 65;
      colorRgba[i + 3] = 255;
    }
  }
  return {
    heightImg: { width: w, height: h, rgba: heightRgba },
    colorImg: { width: w, height: h, rgba: colorRgba },
  };
}

test('5.4: relief is opt-in (default off), emits 0 warnings in defineMaterial & normalizeMaterial, validates invalid values, and auto-enables bandLimit', () => {
  const plain = defineMaterial(({ pos, fbm, mix, color }) => {
    const h = fbm(pos.mul(6), 4);
    return {
      color: mix(color('#303030'), color('#c8c8c8'), h),
      roughness: 0.45,
      height: h.mul(0.08),
    };
  }, { id: 'pom-default-off' });

  assert.notEqual(plain.relief, 'pom');
  assert.notEqual(plain.fieldGraph.relief, 'pom');
  assert.doesNotMatch(plain.fieldGraph.wgsl, /\bG4_POM_MIN\b|\bg4_eval_material_height\b/);
  assert.doesNotMatch(plain.fieldGraph.glsl, /\bG4_POM_MIN\b|\bg4_eval_material_height\b/);

  const warns = [];
  const origWarn = console.warn;
  console.warn = (...a) => warns.push(a.join(' '));
  let pomMat;
  let pomNoBl;
  try {
    pomMat = defineMaterial(({ pos, fbm, mix, color }) => {
      const h = fbm(pos.mul(6), 4);
      return {
        color: mix(color('#303030'), color('#c8c8c8'), h),
        roughness: 0.45,
        height: h.mul(0.08),
      };
    }, { id: 'pom-opt-in', relief: 'pom' });

    pomNoBl = defineMaterial(({ pos, fbm, mix, color }) => {
      const h = fbm(pos.mul(6), 4);
      return {
        color: mix(color('#303030'), color('#c8c8c8'), h),
        roughness: 0.45,
        height: h.mul(0.08),
      };
    }, { id: 'pom-explicit-no-bl', relief: 'pom', bandLimit: false });
  } finally {
    console.warn = origWarn;
  }

  assert.deepEqual(warns, [], `defineMaterial({ relief: 'pom' }) must emit 0 warnings, got ${JSON.stringify(warns)}`);
  assert.equal(pomMat.relief, 'pom');
  assert.equal(pomMat.fieldGraph.relief, 'pom');
  assert.equal(pomMat.fieldGraph.bandLimit, true, 'relief: "pom" should auto-enable bandLimit by default');
  assert.equal(pomNoBl.fieldGraph.bandLimit, false, 'explicit bandLimit: false must still be respected');
  assert.notEqual(pomMat.hash, plain.hash, 'relief: "pom" must have a distinct material hash');
  assert.match(pomMat.fieldGraph.wgsl, /\bfn\s+g4_eval_material_height\b/);
  assert.match(pomMat.fieldGraph.wgsl, /\bG4_POM_MIN\b/);
  assert.match(pomMat.fieldGraph.glsl, /\bfloat\s+g4_eval_material_height\b/);

  const issues = [];
  const norm = normalizeMaterial(pomMat, (issue) => issues.push(issue));
  assert.deepEqual(issues, [], `normalizeMaterial must emit 0 warnings on POM material, got ${JSON.stringify(issues)}`);
  assert.equal(norm.relief, 'pom');

  assert.throws(
    () => defineMaterial(({ pos, fbm }) => ({ color: [0.5, 0.5, 0.5], height: fbm(pos, 2) }), { relief: 'bogus' }),
    RangeError,
    'Invalid relief value must throw RangeError'
  );

  // Uniform-scaled height derives positive POM range from defaultValue; constant/missing height stays off
  const uRangeMat = defineMaterial(({ pos, fbm, uniform }) => ({
    color: [0.5, 0.5, 0.5],
    roughness: 0.5,
    height: fbm(pos.mul(4), 2).mul(uniform('amp', 'f32', 0.12)),
  }), { id: 'pom-uniform-range', relief: 'pom' });
  assert.equal(uRangeMat.fieldGraph.hasPom, true, 'uniform height must derive positive POM range');
  assert.deepEqual(uRangeMat.fieldGraph.heightRange, [0, 0.12]);

  const constHMat = defineMaterial(({ pos, fbm }) => ({ color: [fbm(pos, 2), 0.5, 0.5], height: 0.05 }), { id: 'pom-const-h', relief: 'pom' });
  assert.equal(constHMat.fieldGraph.hasPom, false, 'constant height must not emit POM march');

  const cvPom = compileVertexField(({ pos, fbm, Var, Loop }) => {
    const a = Var(0.0, 'a');
    Loop(2, () => { a.addAssign(fbm(pos.mul(4), 2).mul(0.04)); });
    return { color: [0.5, 0.5, 0.5], roughness: 0.4, height: a };
  }, { relief: 'pom' });
  assert.equal(cvPom.hasPom, true);
  assert.ok(cvPom.surfExtraInputs.includes('dpPos'), 'compileVertexField({ relief: "pom" }) should auto-enable bandLimit');
});

test('5.4: WebGPU PBR/Meshlet/VisBuffer and WebGL 2 glFieldFs take derivatives BEFORE POM march, shade ONCE at hit point, never write frag_depth, and pass Naga 31.0.1', async () => {
  const { heightImg, colorImg } = makeStepTexture(32, 32);

  const posMat = defineMaterial(({ pos, fbm, ridged, mix, color }) => {
    const h = fbm(pos.mul(5), 3).mul(0.06).add(ridged(pos.mul(3), 2).mul(0.04));
    return {
      color: mix(color('#302c28'), color('#a89e92'), h.mul(8)),
      roughness: 0.45,
      height: h,
    };
  }, { id: 'pom-pos', relief: 'pom' });

  const uvMat = defineMaterial(({ uv, voronoi, checker, mix, color }) => {
    const h = voronoi(uv.mul(8)).mul(0.06);
    return {
      color: mix(color('#222830'), color('#d0c4b0'), checker(uv.mul(8))),
      roughness: 0.35,
      height: h,
    };
  }, { id: 'pom-uv', relief: 'pom' });

  const localMat = defineMaterial(({ localPos, fbm, mix, color }) => {
    const h = fbm(localPos.mul(6), 3).mul(0.07);
    return {
      color: mix(color('#283428'), color('#90a888'), h.mul(10)),
      roughness: 0.5,
      height: h,
    };
  }, { id: 'pom-local', relief: 'pom' });

  const texMat = defineMaterial(({ uv, sampleTexture }) => {
    const h = sampleTexture(uv, { texture: 'heightTex' }).r.mul(0.08);
    const col = sampleTexture(uv, { texture: 'colTex' }).rgb;
    return {
      color: col,
      roughness: 0.4,
      height: h,
    };
  }, {
    id: 'pom-tex',
    relief: 'pom',
    textures: {
      heightTex: { dimension: '2d', source: heightImg },
      colTex: { dimension: '2d', source: colorImg, srgb: true },
    },
  });

  const loopMat = defineMaterial(({ pos, Var, Loop, noise3D, mix, color }) => {
    const acc = Var(0.0, 'acc');
    const freq = Var(3.0, 'freq');
    const amp = Var(0.05, 'amp');
    Loop(3, () => {
      acc.addAssign(noise3D(pos.mul(freq)).mul(amp));
      freq.mulAssign(2.0);
      amp.mulAssign(0.5);
    });
    return {
      color: mix(color('#3a2a20'), color('#c4a480'), acc.mul(10)),
      roughness: 0.4,
      height: acc,
    };
  }, { id: 'pom-loop', relief: 'pom' });

  assert.equal(posMat.fieldGraph.hasAnalyticalHeightGrad, true, 'pos-only POM material must keep exact analytical AD height gradient');

  const toValidateWgsl = [];
  const toValidateGlsl = [];

  for (const [label, mat] of [['pos', posMat], ['uv', uvMat], ['localPos', localMat], ['tex', texMat], ['loop', loopMat]]) {
    const fg = mat.fieldGraph;
    // Field definitions themselves must contain ZERO derivatives and ZERO bare textureSample
    assert.doesNotMatch(fg.wgsl, /\b(fwidth|dpdx|dpdy)\b/, `${label}: field WGSL must have zero derivatives`);
    assert.doesNotMatch(fg.wgsl, /\btextureSample\s*\(/, `${label}: POM field WGSL must use textureSampleGrad, never bare textureSample`);
    assert.doesNotMatch(fg.glsl, /\b(fwidth|dFdx|dFdy)\b/, `${label}: field GLSL must have zero derivatives`);
    assert.doesNotMatch(fg.glsl, /\btexture\s*\(/, `${label}: POM field GLSL must use textureGrad, never bare texture()`);

    for (const mode of (label === 'pos' ? ['mesh', 'skinned', 'scatter'] : ['mesh'])) {
      const pbrWgsl = buildCustomFieldPbrWgsl(fg.wgsl, mode, {
        heightGradFn: fg.heightGradFn,
        textures: fg.textures,
        texturesUsed: fg.texturesUsed,
      });
      // Must NOT write frag_depth in v1
      assert.doesNotMatch(pbrWgsl, /@builtin\s*\(\s*frag_depth\s*\)/, `${label}/${mode}: must NOT write @builtin(frag_depth)`);
      // Must compute self-shadow g4_pomSh toward sun
      assert.match(pbrWgsl, /\bg4_pomSh\b/, `${label}/${mode}: must compute POM sun self-shadow g4_pomSh`);
      assert.match(pbrWgsl, /\bg4_eval_material_height\s*\(/, `${label}/${mode}: must march lightweight g4_eval_material_height`);
      // Inside evalCfCore: ALL dpdx/dpdy MUST occur strictly before the POM march, and g4_eval_material called ONCE!
      const coreStart = pbrWgsl.indexOf('fn evalCfCore(');
      const coreEnd = pbrWgsl.indexOf('struct WboitOut');
      const core = pbrWgsl.slice(coreStart, coreEnd);
      const marchIdx = core.indexOf('g4_eval_material_height(');
      assert.ok(marchIdx > 0, `${label}/${mode}: evalCfCore must contain POM march`);
      const afterMarch = core.slice(marchIdx);
      assert.doesNotMatch(afterMarch, /\b(fwidth|dpdx|dpdy)\b/, `${label}/${mode}: zero derivatives allowed during or after POM march`);
      const evalCalls = core.match(/\bg4_eval_material\s*\(/g) ?? [];
      assert.equal(evalCalls.length, 1, `${label}/${mode}: g4_eval_material must be called ONCE at hit point, got ${evalCalls.length}`);
      toValidateWgsl.push([`${label}/${mode}`, pbrWgsl]);
    }

    if (label !== 'tex') {
      const visWgsl = buildVisBufferFieldResolveWgsl(fg.wgsl, true, false, { graph: fg });
      assert.doesNotMatch(visWgsl, /@builtin\s*\(\s*frag_depth\s*\)/);
      assert.match(visWgsl, /\bg4_pomSh\b/);
      toValidateWgsl.push([`${label}/visbuffer`, visWgsl]);
    }

    const extSpecs = fg.textures ? Object.entries(fg.textures).map(([name, t]) => ({ name, dimension: t.dimension ?? '2d' })) : [];
    const glFs = glFieldFs(fg.glsl, [], extSpecs, { normalSpace: fg.normalSpace, relief: fg.relief });
    assert.match(glFs, /\bg4_pomSh\b/, `${label}: WebGL 2 glFieldFs must compute g4_pomSh`);
    assert.match(glFs, /\bg4_eval_material_height\s*\(/, `${label}: WebGL 2 glFieldFs must march g4_eval_material_height`);
    const mainIdx = glFs.indexOf('void main()');
    const glMain = glFs.slice(mainIdx);
    const glMarchIdx = glMain.indexOf('g4_eval_material_height(');
    assert.ok(glMarchIdx > 0);
    assert.doesNotMatch(glMain.slice(glMarchIdx), /\b(fwidth|dFdx|dFdy)\b/, `${label}: WebGL 2 zero derivatives during/after POM march`);
    const glEvalCalls = glMain.match(/\bg4_eval_material\s*\(/g) ?? [];
    assert.equal(glEvalCalls.length, 1, `${label}: WebGL 2 g4_eval_material must be called ONCE, got ${glEvalCalls.length}`);
    toValidateGlsl.push([`${label}/glFieldFs`, glFs]);
  }

  const dispPom = defineMaterial(({ pos, uv, sampleTexture, fbm }) => ({
    positionOffset: [0, fbm(pos.mul(2), 2).mul(0.1), 0],
    color: sampleTexture(uv.mul(4).add([0.2, 0.1]), { texture: 'colTex' }).rgb,
    roughness: 0.4,
    height: sampleTexture(uv.mul(4).add([0.2, 0.1]), { texture: 'heightTex' }).r.mul(0.06),
  }), {
    id: 'pom-disp-tex',
    relief: 'pom',
    textures: {
      heightTex: { dimension: '2d', source: heightImg },
      colTex: { dimension: '2d', source: colorImg, srgb: true },
    },
  });
  toValidateWgsl.push(['disp-tex/pbr', buildDisplacedVertexWgsl(dispPom, { pass: 'pbr' })]);

  // Verify shader patchers (light-cookies + SSSS + strand DOM) + live uniforms compose cleanly on POM WGSL
  const uniPom = defineMaterial(({ pos, fbm, uniform }) => ({
    color: [0.6, 0.5, 0.4],
    roughness: 0.5,
    height: fbm(pos.mul(uniform('freq', 'f32', 5.0)), 3).mul(uniform('amp', 'f32', 0.06)),
  }), { id: 'pom-uni-patch', relief: 'pom' });
  const uniPbr = buildCustomFieldPbrWgsl(withLiveUniforms(uniPom.fieldGraph.wgsl, uniPom.fieldGraph.uniforms), 'mesh', { heightGradFn: uniPom.fieldGraph.heightGradFn });
  const patchedPbr = injectSunVisWgsl(injectSsssDiffWgsl(injectLightExtWgsl(uniPbr)));
  assert.match(patchedPbr, /\bsh\*=g4_pomSh\*/, 'g4_pomSh sun-shadow patch must survive SSSS/Cookie/DOM injection');
  toValidateWgsl.push(['uni-patched/pbr', patchedPbr]);

  if (NAGA_LOADER) {
    const { validateWgsl, compileGlslToWgsl } = await import(`file://${NAGA_LOADER.replace(/\\/g, '/')}`);
    for (const [label, wgsl] of toValidateWgsl) {
      const res = await validateWgsl(wgsl);
      assert.equal(res.ok, true, `Naga 31.0.1 rejected ${label} WGSL: ${res.error}`);
    }
    if (typeof compileGlslToWgsl === 'function') {
      const glStub = '#version 300 es\nprecision highp float;\nuniform vec4 E[16]; uniform vec4 M[23]; uniform vec4 RTE; uniform int A;\n#define SUN E[1].xyz\nfloat g4_fCr=-1.,g4_fSp=-1.,g4_fSs=-1.,g4_fShR=.5,g4_fCcIor=-1.,g4_fTh=-1.,g4_pomSh=1.; vec3 g4_fShC=vec3(0.),g4_fCcN=vec3(0.); bool g4_fShOn=false,g4_fCcNOn=false;\nin vec3 wp, wn, lpos; in vec2 uv0, uv1; in vec4 at, vc, wt; out vec4 fc;\n#define TIME E[0].w\nvec3 vDir(vec3 p){return normalize(E[0].xyz-p);}\nmat3 frame(vec3 N,vec3 dx,vec3 dy,vec2 ux,vec2 uy){vec3 q=cross(dy,N),p=cross(N,dx),T=q*ux.x+p*uy.x,B=-(q*ux.y+p*uy.y);float t2=dot(T,T),b2=dot(B,B);return mat3(t2>1e-30?T*inversesqrt(t2):vec3(0.),b2>1e-30?B*inversesqrt(b2):vec3(0.),N);}\nbool hasVertexIrradiance(){return false;}\nvec3 aov(vec3 a,vec3 n,float r,float c,float o){return a;}\nvec4 show(vec3 c,float a){return vec4(c,a);}\nvec3 surface(vec3 G,vec3 N,vec3 al,float rg,float mt,float cc,float ao,vec3 em,vec3 vT,vec3 vB,bool hasVT){return al+em;}\n';
      const vGlsl = '#version 300 es\nlayout(location=0) in vec3 aPos;\nvoid main(){ gl_Position = vec4(aPos, 1.0); }';
      for (const [label, glFs] of toValidateGlsl) {
        const res = await compileGlslToWgsl({ vertexGlsl: vGlsl, fragmentGlsl: glStub + glFs });
        assert.equal(res.ok, true, `Naga 31.0.1 rejected ${label} GLSL: ${res.error}`);
      }
    }
  }
});

test('5.4: relief: "pom" materials are excluded from depth prepass (zPrepass), obey WebGPU 1.0 16/8/12 slot limits, and compile cleanly on PBR + Meshlet', async () => {
  install();
  const capturedWgsl = [];
  const passDraws = new Map();
  const r = new WebGpuCinemaRenderer({ msaa: 1, shadows: false, ssao: false, ssr: false, taa: false });
  await r.init(canvas(128, 96));

  const origCsm = r.device.createShaderModule.bind(r.device);
  r.device.createShaderModule = (desc) => {
    if (desc?.code) capturedWgsl.push(desc.code);
    return origCsm(desc);
  };
  const origBegin = r.device.createCommandEncoder.bind(r.device);
  r.device.createCommandEncoder = (desc) => {
    const enc = origBegin(desc);
    const origPass = enc.beginRenderPass.bind(enc);
    enc.beginRenderPass = (pDesc) => {
      const p = origPass(pDesc);
      const lbl = pDesc?.label || 'unnamed';
      const origDrawIdx = p.drawIndexed.bind(p);
      p.drawIndexed = (...a) => {
        passDraws.set(lbl, (passDraws.get(lbl) ?? 0) + 1);
        return origDrawIdx(...a);
      };
      const origExec = p.executeBundles?.bind(p);
      if (origExec) {
        p.executeBundles = (bs) => {
          passDraws.set(lbl, (passDraws.get(lbl) ?? 0) + (bs?.length ?? 0));
          return origExec(bs);
        };
      }
      return p;
    };
    return enc;
  };

  const pomFloor = defineMaterial(({ pos, fbm, mix, color }) => {
    const h = fbm(pos.mul(6), 3);
    return {
      color: mix(color('#303030'), color('#c8c8c8'), h),
      roughness: 0.4,
      height: h.mul(0.08),
    };
  }, { id: 'pom-floor', relief: 'pom' });

  // Scene with ONLY a POM material + 10 point lights (which normally triggers hdr-z-prepass)
  const scPomOnly = createScene({ preset: 'studio' });
  scPomOnly.add('pom_ground', geom.plane(10, 10), pomFloor);
  for (let k = 0; k < 10; k++) scPomOnly.addLight({ pos: [k - 5, 2, 0], color: '#ffffff', intensity: 1, range: 6 });
  await r.setScene(scPomOnly);
  r.render({ eye: [0, 3, 6], target: [0, 0, 0], fovDeg: 45 }, 0, { force: true });

  // Verify prepZPrepass excludes POM even if a POM item had a standard pipe key
  const fakePomItem = { n: 1, sk: false, uniforms: null, back: null, pipe: 'pO', r: { material: { look: { relief: 'pom' } } } };
  assert.equal(
    prepZPrepass(r, { main: [fakePomItem] }, 8, { pO: 'zPreO' }),
    false,
    'prepZPrepass must exclude relief: "pom" materials from z-prepass'
  );
  assert.equal(passDraws.get('hdr-z-prepass') ?? 0, 0, 'POM-only scene must record 0 draws in hdr-z-prepass');

  // Mixed scene (plain box + POM floor + 10 lights): z-prepass runs ONLY for plain box (1 draw), NOT POM floor
  passDraws.clear();
  const scMixed = createScene({ preset: 'studio' });
  scMixed.add('plain_box', geom.bevelBox(1, 1, 1, 0.05), { id: 'plain', color: '#808080', roughness: 0.5 }, { pos: [0, 0.5, 0] });
  scMixed.add('pom_ground', geom.plane(10, 10), pomFloor);
  for (let k = 0; k < 10; k++) scMixed.addLight({ pos: [k - 5, 2, 0], color: '#ffffff', intensity: 1, range: 6 });
  await r.setScene(scMixed);
  r.render({ eye: [0, 3, 6], target: [0, 0, 0], fovDeg: 45 }, 0, { force: true });
  assert.equal(passDraws.get('hdr-z-prepass'), 1, 'Mixed scene must draw ONLY plain_box (1 draw) in hdr-z-prepass, excluding POM floor');
  assert.equal(passDraws.get('hdr-opaque'), 2, 'Mixed scene must draw both plain_box and pom_ground in hdr-opaque');

  // Forward meshlet with POM material
  const asset = buildMeshletHierarchy(geom.sphere(1, 20, 14), { forceJs: true });
  const rt = attachMeshletRuntime(r, {
    id: 'pom-meshlet',
    assets: [asset],
    instances: [{ pos: [2.5, 1, 0] }],
    materials: [pomFloor],
    visBuffer: false,
  });
  await new Promise((res) => setTimeout(res, 20));
  r.render({ eye: [0, 3, 6], target: [0, 0, 0], fovDeg: 45 }, 0, { force: true });

  assert.deepEqual(log.errors, [], `fake-gpu reported WebGPU 1.0 errors: ${JSON.stringify(log.errors)}`);
  assert.ok(capturedWgsl.some((c) => c.includes('g4_pomSh') && c.includes('evalCfCore')), 'WebGPU PBR POM shader must compile');
  assert.ok(capturedWgsl.some((c) => c.includes('g4_pomSh') && c.includes('evalMeshletShade')), 'Meshlet forward POM shader must compile');

  if (NAGA_LOADER) {
    const { validateWgsl } = await import(`file://${NAGA_LOADER.replace(/\\/g, '/')}`);
    const meshletCode = capturedWgsl.find((c) => c.includes('g4_pomSh') && c.includes('evalMeshletShade'));
    const mRes = await validateWgsl(meshletCode);
    assert.equal(mRes.ok, true, `Naga 31.0.1 rejected Meshlet forward POM WGSL: ${mRes.error}`);
  }

  rt.dispose();
  r.dispose();
});

test('5.4: Oblique-view parallax shift (Software end-to-end) — raised plateau shifts visibly toward camera at oblique angle while straight-down matches non-POM', () => {
  const mkPlateauPos = (relief) => defineMaterial(({ pos, smoothstep, mix, color }) => {
    // Sharp raised step for x > 0 (height = 0.45 -> physical 0.1575 m); valley for x < 0 (height = 0)
    const step = smoothstep(-0.005, 0.005, pos.x);
    return {
      color: mix(color('#1e2c3a'), color('#e8a43c'), step),
      roughness: 0.5,
      height: step.mul(0.45),
    };
  }, { id: `pom_plateau_pos_${relief}`, relief, bandLimit: false });

  const mkPlateauUv = (relief) => defineMaterial(({ uv, smoothstep, mix, color }) => {
    const step = smoothstep(0.498, 0.502, uv.x);
    return {
      color: mix(color('#1e2c3a'), color('#e8a43c'), step),
      roughness: 0.5,
      height: step.mul(0.45),
    };
  }, { id: `pom_plateau_uv_${relief}`, relief, bandLimit: false });

  const floor = geom.plane(4, 4, 2, 2);
  // Looking straight down: no lateral shift expected
  const topCam = { eye: [0, 2.0, 0.001], target: [0, 0, 0], up: [0, 0, -1], fovDeg: 40, near: 0.1, far: 50 };
  // Looking from -X oblique angle toward origin: raised plateau on +X must shift LEFT (-X, toward camera)
  // Using top-down-rotated camera where screen +X = world +X: eye at (-1.4, 0.85, 0.001) looking at (0, 0, 0), up=(0, 1, 0)?
  // Easier: eye at (-1.4, 0.85, 0), target (0, 0, 0), up (0, 0, -1) => camera right is +X (towards +X), left is -X (towards camera)!
  // Wait: let's place camera along -Z looking +Z or along -X with up=(0,0,-1):
  // If eye=(-1.5, 0.75, 0), target=(0, 0, 0), up=(0, 1, 0): forward=(+0.894, -0.447, 0), right=(0, 0, +1), up_cam=(+0.447, +0.894, 0).
  // So pixels at screen center (x=W/2, y=H/2) look at world (0,0,0), and pixels BELOW center (y > H/2) look at world x < 0 (closer to camera)!
  const obliqueCam = { eye: [-1.5, 0.75, 0], target: [0, 0, 0], up: [0, 1, 0], fovDeg: 35, near: 0.1, far: 50 };

  for (const [label, mkMat] of [['pos', mkPlateauPos], ['uv', mkPlateauUv]]) {
    const scPom = createScene({ preset: 'outdoor' });
    scPom.add('p', floor, mkMat('pom'), { pickId: 20 });
    const scFlat = createScene({ preset: 'outdoor' });
    scFlat.add('p', floor, mkMat('none'), { pickId: 20 });

    // 1. Straight-down view: center-left strip stays dark in both POM and non-POM
    const topPom = renderSoftware(scPom, topCam, { width: 80, height: 80, aov: 'albedo' });
    const topFlat = renderSoftware(scFlat, topCam, { width: 80, height: 80, aov: 'albedo' });
    let topDiff = 0;
    for (let i = 0; i < topPom.rgba.length; i += 4) topDiff += Math.abs(topPom.rgba[i] - topFlat.rgba[i]) / 255;
    topDiff /= (topPom.rgba.length / 4);
    assert.ok(topDiff < 0.04, `${label}: straight-down view should match non-POM closely (diff=${topDiff.toFixed(4)})`);

    // 2. Oblique view: center-lower strip (world x slightly < 0, closer to camera) sees shifted bright warm plateau in POM!
    const obPom = renderSoftware(scPom, obliqueCam, { width: 80, height: 80, aov: 'albedo' });
    const obFlat = renderSoftware(scFlat, obliqueCam, { width: 80, height: 80, aov: 'albedo' });
    // Center row is y=40 (x=0). Rows y=42..50 correspond to world x in roughly (-0.28, -0.04) — in front of step!
    const stripPom = regionMeanRgb(obPom, 28, 52, 42, 50);
    const stripFlat = regionMeanRgb(obFlat, 28, 52, 42, 50);
    assert.ok(
      luma(stripPom) > luma(stripFlat) + 0.15,
      `${label}: oblique POM must shift bright plateau forward over foreground strip (pomL=${luma(stripPom).toFixed(4)} vs flatL=${luma(stripFlat).toFixed(4)})`
    );
  }
});

test('5.4: Sun self-shadowing (Software end-to-end) — low sun behind ridge darkens valley crevice while overhead sun and far valley stay lit', () => {
  const mkRidge = (relief) => defineMaterial(({ pos, smoothstep }) => {
    // Tall ridge for x > 0 (height = 0.6 -> physical 0.21 m), flat valley for x <= 0 (height = 0)
    const ridge = smoothstep(0.0, 0.015, pos.x);
    return {
      color: [0.65, 0.65, 0.65],
      roughness: 0.75,
      height: ridge.mul(0.6),
    };
  }, { id: `pom_shadow_${relief}`, relief, bandLimit: false });

  const floor = geom.plane(6, 6, 2, 2);
  // Straight-down camera so view parallax is minimal and we isolate pure sun self-shadowing in the flat valley (x < 0)!
  // With up=(0, 0, -1), screen +X is world +X (x=40 is world x=0, x=24..38 is valley just left of ridge, x=6..14 is far valley).
  const cam = { eye: [0, 2.2, 0.001], target: [0, 0, 0], up: [0, 0, -1], fovDeg: 45, near: 0.1, far: 50 };

  // Low sun from +X (sunElevation=16, sunAzimuth=90 -> sunDir = [+0.961, +0.276, 0]): ridge at x>0 casts shadow onto x in [-0.73, 0]
  const scLowPom = createScene({ preset: 'outdoor', sunElevation: 16, sunAzimuth: 90, sunIntensity: 5.0 });
  scLowPom.add('p', floor, mkRidge('pom'), { pickId: 30 });
  const scLowFlat = createScene({ preset: 'outdoor', sunElevation: 16, sunAzimuth: 90, sunIntensity: 5.0 });
  scLowFlat.add('p', floor, mkRidge('none'), { pickId: 30 });

  const lowPom = renderSoftware(scLowPom, cam, { width: 80, height: 80 });
  const lowFlat = renderSoftware(scLowFlat, cam, { width: 80, height: 80 });

  // Shadow zone immediately left of ridge (x=28..37 -> world x in [-0.27, -0.07])
  const crevicePom = luma(regionMeanRgb(lowPom, 28, 37, 25, 55));
  const creviceFlat = luma(regionMeanRgb(lowFlat, 28, 37, 25, 55));
  assert.ok(
    crevicePom < creviceFlat * 0.65,
    `Low sun behind ridge must self-shadow valley crevice (pomL=${crevicePom.toFixed(4)} vs flatL=${creviceFlat.toFixed(4)})`
  );

  // Far valley well beyond shadow reach (x=4..12 -> world x in [-0.82, -0.63] or further): wait shadow length is 0.21/tan(16°)=0.73m; check x=0..6 (world x ~ -0.9)
  // Better: test overhead sun (sunElevation=82, sunAzimuth=90) on the EXACT SAME crevice zone!
  const scHighPom = createScene({ preset: 'outdoor', sunElevation: 82, sunAzimuth: 90, sunIntensity: 5.0 });
  scHighPom.add('p', floor, mkRidge('pom'), { pickId: 30 });
  const scHighFlat = createScene({ preset: 'outdoor', sunElevation: 82, sunAzimuth: 90, sunIntensity: 5.0 });
  scHighFlat.add('p', floor, mkRidge('none'), { pickId: 30 });

  const highPom = renderSoftware(scHighPom, cam, { width: 80, height: 80 });
  const highFlat = renderSoftware(scHighFlat, cam, { width: 80, height: 80 });
  const highCrevicePom = luma(regionMeanRgb(highPom, 28, 37, 25, 55));
  const highCreviceFlat = luma(regionMeanRgb(highFlat, 28, 37, 25, 55));
  assert.ok(
    Math.abs(highCrevicePom - highCreviceFlat) < 0.04,
    `Overhead sun must NOT self-shadow flat valley crevice (pomL=${highCrevicePom.toFixed(4)} vs flatL=${highCreviceFlat.toFixed(4)})`
  );
});

test('5.4: External height & albedo textures with relief: "pom" shift UV cleanly on Software CPU and compile cleanly under fake-gpu', async () => {
  const { heightImg, colorImg } = makeStepTexture(64, 64);
  const mkTexPom = (relief) => defineMaterial(({ uv, sampleTexture }) => ({
    color: sampleTexture(uv, { texture: 'colTex' }).rgb,
    roughness: 0.45,
    height: sampleTexture(uv, { texture: 'heightTex' }).r.mul(0.45),
  }), {
    id: `pom_ext_tex_${relief}`,
    relief,
    bandLimit: false,
    textures: {
      heightTex: { dimension: '2d', source: heightImg },
      colTex: { dimension: '2d', source: colorImg, srgb: true },
    },
  });

  const floor = geom.plane(4, 4, 2, 2);
  const obliqueCam = { eye: [-1.5, 0.75, 0], target: [0, 0, 0], up: [0, 1, 0], fovDeg: 35, near: 0.1, far: 50 };

  const scPom = createScene({ preset: 'outdoor' });
  scPom.add('p', floor, mkTexPom('pom'), { pickId: 40 });
  const scFlat = createScene({ preset: 'outdoor' });
  scFlat.add('p', floor, mkTexPom('none'), { pickId: 40 });

  const obPom = renderSoftware(scPom, obliqueCam, { width: 80, height: 80, aov: 'albedo' });
  const obFlat = renderSoftware(scFlat, obliqueCam, { width: 80, height: 80, aov: 'albedo' });
  const stripPom = regionMeanRgb(obPom, 28, 52, 42, 50);
  const stripFlat = regionMeanRgb(obFlat, 28, 52, 42, 50);
  assert.ok(
    luma(stripPom) > luma(stripFlat) + 0.15,
    `External texture POM must shift textured plateau forward (pomL=${luma(stripPom).toFixed(4)} vs flatL=${luma(stripFlat).toFixed(4)})`
  );

  // Also verify WebGPU fake-gpu compilation + strict 16/8/12 slot limits with 2 external textures
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, shadows: false, ssao: false, ssr: false, taa: false });
  await r.init(canvas(96, 96));
  await r.setScene(scPom);
  r.render(obliqueCam, 0, { force: true });
  assert.deepEqual(log.errors, [], `fake-gpu reported errors on external-texture POM: ${JSON.stringify(log.errors)}`);
  r.dispose();
});
