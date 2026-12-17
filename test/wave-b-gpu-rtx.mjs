#!/usr/bin/env node
// Wave B (v1.7.0) Live RTX 3060 Hardware GPU Verification Runner (Probes WB-1 through WB-6)
// Proves every Wave B PBR/SSSS/Field/Strand upgrade & Astra G-04/G-05/G-06 fix on real RTX 3060 pixels (0 Dawn/GL errors).
import { inflateSync } from 'node:zlib';
import { openChrome, serve } from '../scripts/chrome.mjs';

const WIDTH = 640;
const HEIGHT = 360;
const paeth = (a, b, c) => { const p = a + b - c, pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c); return pa <= pb && pa <= pc ? a : (pb <= pc ? b : c); };

function decodePngRgba(bytes) {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let width = 0, height = 0, colorType = 0, off = 8;
  const idats = [];
  while (off + 8 <= bytes.byteLength) {
    const len = dv.getUint32(off, false);
    const type = String.fromCharCode(bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]);
    const start = off + 8, end = start + len;
    if (type === 'IHDR') { width = dv.getUint32(start, false); height = dv.getUint32(start + 4, false); colorType = bytes[start + 9]; }
    else if (type === 'IDAT') idats.push(bytes.subarray(start, end));
    else if (type === 'IEND') break;
    off = end + 4;
  }
  const ch = colorType === 6 ? 4 : colorType === 2 ? 3 : 4;
  const raw = inflateSync(Buffer.concat(idats)), stride = width * ch, out = new Uint8Array(width * height * 4);
  const prev = new Uint8Array(stride), cur = new Uint8Array(stride);
  let p = 0;
  for (let y = 0; y < height; y++) {
    const f = raw[p++];
    for (let x = 0; x < stride; x++) {
      const v = raw[p++], a = x >= ch ? cur[x - ch] : 0, b = prev[x], c = x >= ch ? prev[x - ch] : 0;
      cur[x] = (f === 0 ? v : f === 1 ? v + a : f === 2 ? v + b : f === 3 ? v + ((a + b) >> 1) : v + paeth(a, b, c)) & 255;
    }
    for (let x = 0; x < width; x++) {
      const s = x * ch, d = (y * width + x) * 4;
      out[d] = cur[s]; out[d + 1] = cur[s + 1]; out[d + 2] = cur[s + 2]; out[d + 3] = ch === 4 ? cur[s + 3] : 255;
    }
    prev.set(cur);
  }
  return { width, height, rgba: out };
}

function regionStats(pngBuf, x0, y0, x1, y1) {
  const { width, height, rgba } = decodePngRgba(pngBuf);
  let r = 0, g = 0, b = 0, maxR = 0, maxG = 0, maxB = 0, maxL = 0, n = 0;
  for (let y = Math.max(0, y0); y < Math.min(height, y1); y++) {
    for (let x = Math.max(0, x0); x < Math.min(width, x1); x++) {
      const i = (y * width + x) * 4, rv = rgba[i], gv = rgba[i + 1], bv = rgba[i + 2];
      const l = 0.2126 * rv + 0.7152 * gv + 0.0722 * bv;
      r += rv; g += gv; b += bv;
      if (rv > maxR) maxR = rv; if (gv > maxG) maxG = gv; if (bv > maxB) maxB = bv; if (l > maxL) maxL = l;
      n++;
    }
  }
  const k = n ? 1 / n : 1;
  return { r: +(r * k).toFixed(2), g: +(g * k).toFixed(2), b: +(b * k).toFixed(2), luma: +((0.2126 * r + 0.7152 * g + 0.0722 * b) * k).toFixed(2), maxR, maxG, maxB, maxL: +maxL.toFixed(2) };
}

const PROBE_HTML = `<!doctype html><html><body style="margin:0;background:#000;overflow:hidden"><div id="stage" style="width:${WIDTH}px;height:${HEIGHT}px"></div><script type="module">
import { createScene, defineMaterial, geom, mat4, mountViewer } from '/src/index.mjs';
import { uploadTexture } from '/src/field/compute-graph.mjs';
import { createSkeleton } from '/src/anim/index.mjs';
import { LIGHTING_HELPERS_WGSL } from '/src/gpu/index.mjs';
import { buildMeshletHierarchy, attachMeshletRuntime, MESHLET_VIEW_UNPACK_WGSL } from '/src/meshlet/public.mjs';

let curViewer = null, curRt = null;
const clearStage = () => {
  if (curRt) { try { curRt.dispose(); } catch {} curRt = null; }
  if (curViewer) { try { curViewer.dispose(); } catch {} curViewer = null; }
  const s = document.getElementById('stage'); s.innerHTML = ''; return s;
};
const quad = (w = 2, h = 2) => ({
  positions: new Float32Array([-w/2,-h/2,0, w/2,-h/2,0, w/2,h/2,0, -w/2,h/2,0]),
  normals: new Float32Array([0,0,1, 0,0,1, 0,0,1, 0,0,1]),
  uvs: new Float32Array([0,0, 1,0, 1,1, 0,1]),
  indices: new Uint32Array([0,1,2, 0,2,3]),
});
const makeRun = async (scene, mountOpts, cam, frames = 3, afterMount = null) => {
  const stage = clearStage();
  const errs = [], warns = [];
  const ow = console.warn, oe = console.error;
  console.warn = (...a) => { warns.push(a.join(' ')); ow(...a); };
  console.error = (...a) => { errs.push(a.join(' ')); oe(...a); };
  try {
    const v = await mountViewer(stage, scene, { autoFrame: false, continuous: false, ...mountOpts });
    curViewer = v;
    if (cam) v.setCamera(cam, { immediate: true });
    if (afterMount) await afterMount(v);
    await v.whenReady();
    for (let i = 0; i < frames; i++) await v.advance(1 / 60);
    await v.getLastSubmissionPromise();
    const tel = v.getTelemetry();
    if (tel.uncapturedErrors > 0) errs.push('uncapturedErrors=' + tel.uncapturedErrors);
    return { v, backend: v.backend, errs, warns, tel };
  } finally { console.warn = ow; console.error = oe; }
};
const transMat4 = (tx, ty = 0, tz = 0) => new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, tx,ty,tz,1]);

window.__wb = {
  // WB-1 (GE-111): Per-pixel field thickness driving SSSS backlit thin-tissue transmission (night preset = zero studio softboxes!)
  async wb1() {
    const sc = createScene({ preset: 'night', sunAzimuth: 180, sunElevation: 5, sunIntensity: 5.0, ambientIntensity: 0.0, backgroundColor: '#000000', bloomStrength: 0, vignette: 0 });
    const mat = defineMaterial((c) => ({
      color: c.vec3(0.75, 0.55, 0.45),
      roughness: 0.5,
      thickness: c.select(c.uv.x.lt(0.5), 0.02, 0.98),
      sss: 0.8,
    }), { id: 'thinField', ssss: true, ssssRadius: 0.004, ssssStrength: 1.0, thickness: 1.0 });
    sc.add('q', quad(2.4, 1.4), mat, { pos: [0, 0, 0] });
    const r = await makeRun(sc, { toneMapping: 'none', taa: false, msaa: 1, shadows: true, ssr: false, ssao: false }, { eye: [0, 0, 2.3], target: [0, 0, 0], fovDeg: 40 }, 4);
    return { backend: r.backend, errs: r.errs, warns: r.warns };
  },

  // WB-2 (GE-112 & GE-028): clearcoatIor 1.5 vs 1.333 & clearcoatRoughness 0.02 vs 0.05 peak on on-axis N==H quad + studio coat fallback golden
  async wb2(mode) {
    if (mode === 'studioCoat') {
      const sc = createScene({ preset: 'studio', cloudCoverage: 0 }), mesh = geom.sphere(0.5, 32, 24);
      sc.add('floor', geom.plane(30, 30), { color: [0.4, 0.4, 0.4], roughness: 0.9 });
      sc.add('coat', mesh, { color: [0.05, 0.15, 0.5], roughness: 0.6, clearcoat: 1, clearcoatRoughness: 0.05 }, { pos: [0.65, 0.5, -0.8] });
      const stage = clearStage();
      stage.style.width = '300px'; stage.style.height = '190px';
      const v = await mountViewer(stage, sc, { autoFrame: false, continuous: false, taa: false, msaa: 1 });
      curViewer = v;
      v.setCamera({ eye: [0, 3.2, 5.2], target: [0, 0.4, 0], fovDeg: 45, near: 0.05, far: 500 }, { immediate: true });
      await v.whenReady();
      await v.advance(1.0);
      await v.getLastSubmissionPromise();
      return { backend: v.backend, errs: [], warns: [] };
    }
    document.getElementById('stage').style.width = '${WIDTH}px';
    document.getElementById('stage').style.height = '${HEIGHT}px';
    const sc = createScene({ preset: 'night', sunIntensity: 0, ambientIntensity: 0, backgroundColor: '#000000', bloomStrength: 0, vignette: 0 });
    if (mode === 'r002' || mode === 'r005') {
      // Exact on-axis N == H == +Z quad with narrow 4° FOV (1 px = 0.011° < 0.023° lobe): r=0.02 specular peak is ~6.25x brighter than r=0.05!
      // Light at z=1.0 with intensity=0.0005 keeps at=0.00046 >> 1e-4 cutoff while r=0.05 stays ~130 and r=0.02 peaks at 255!
      sc.addLight({ pos: [0, 0, 1.0], color: '#ffffff', intensity: 0.0005, range: 20 });
      const cr = mode === 'r002' ? 0.02 : 0.05;
      sc.add('q0', quad(1.4, 1.4), { id: mode, color: [0.0, 0.0, 0.0], roughness: 0.95, clearcoat: 1, clearcoatRoughness: cr, clearcoatIor: 1.5, geometricAA: false });
    } else {
      sc.addLight({ pos: [0, 0, 2.6], color: '#ffffff', intensity: 0.35, range: 20 });
      const isField = mode.startsWith('fieldIor');
      const ior = mode.endsWith('1333') ? 1.333 : 1.5;
      const mat = isField
        ? defineMaterial(() => ({ color: [0.0, 0.0, 0.0], roughness: 0.95, clearcoat: 1, clearcoatRoughness: 0.14, clearcoatIor: ior }), { id: mode, geometricAA: false })
        : { id: mode, color: [0.0, 0.0, 0.0], roughness: 0.95, clearcoat: 1, clearcoatRoughness: 0.14, clearcoatIor: ior, geometricAA: false };
      sc.add('q0', quad(1.4, 1.4), mat);
    }
    const camFov = (mode === 'r002' || mode === 'r005') ? 4 : 40;
    const r = await makeRun(sc, { toneMapping: 'none', taa: false, msaa: 1, shadows: false, ssr: false, ssao: false }, { eye: [0, 0, 3.0], target: [0, 0, 0], fovDeg: camFov }, 3);
    return { backend: r.backend, errs: r.errs, warns: r.warns };
  },

  // WB-3 (GE-136): clearcoatNormal field channel + clearcoatNormalTexture independent of base normal (night preset = zero softbox bounce!)
  async wb3(mode) {
    document.getElementById('stage').style.width = '${WIDTH}px';
    document.getElementById('stage').style.height = '${HEIGHT}px';
    const sc = createScene({ preset: 'night', sunIntensity: 0, ambientIntensity: 0, backgroundColor: '#000000', bloomStrength: 0, vignette: 0 });
    sc.addLight({ pos: [2.2, 0, 2.0], color: '#ffffff', intensity: 22, range: 20 });
    if (mode === 'field') {
      const mat = defineMaterial((c) => ({
        color: [0.0, 0.0, 0.0],
        roughness: 0.95,
        clearcoat: 1.0,
        clearcoatRoughness: 0.15,
        clearcoatNormal: c.select(c.uv.x.lt(0.5), c.vec3(0.55, 0, 0.835), c.vec3(-0.55, 0, 0.835)),
      }), { id: 'ccNField', geometricAA: false });
      sc.add('q', quad(2.4, 1.4), mat);
    } else {
      const rgba = new Uint8Array(4 * 2 * 4);
      for (let y = 0; y < 2; y++) for (let x = 0; x < 4; x++) {
        const o = (y * 4 + x) * 4;
        // Exact same ±0.55 tangent-space X tilt as wb3('field'): (0.55*0.5+0.5)*255 = 198, (-0.55*0.5+0.5)*255 = 57
        rgba[o] = x < 2 ? 198 : 57; rgba[o + 1] = 128; rgba[o + 2] = 234; rgba[o + 3] = 255;
      }
      sc.add('q', quad(2.4, 1.4), {
        id: 'ccNTex', color: [0.0, 0.0, 0.0], roughness: 0.95, clearcoat: 1.0, clearcoatRoughness: 0.15, geometricAA: false,
        clearcoatNormalTexture: { rgba, width: 4, height: 2, srgb: false },
      });
    }
    const r = await makeRun(sc, { toneMapping: 'none', taa: false, msaa: 1, shadows: false, ssr: false, ssao: false }, { eye: [0, 0, 2.3], target: [0, 0, 0], fovDeg: 40 }, 3);
    const fields = [...(r.v.renderer?._pipes?.fields?.values?.() ?? [])].map((f) => ({ id: f.id, broken: f.broken }));
    const traits = r.v.renderer?._pipes?.traits ?? null;
    const drawPipes = (r.v.renderer?._world?.lists?.main ?? []).map((g) => g.pipe);
    const matNormStr = r.v.renderer?._world?.materials?.f32?.[15] ?? null;
    return { backend: r.backend, errs: r.errs, warns: r.warns, fields, traits, drawPipes, matNormStr };
  },

  // WB-4 (GE-114, GE-145, GE-138, GE-137): sampleTexture({level}), loadTexture, fwidth, normalSpace:'world' on BOTH WebGPU & WebGL 2
  async wb4(preferredBackend) {
    document.getElementById('stage').style.width = '${WIDTH}px';
    document.getElementById('stage').style.height = '${HEIGHT}px';
    const sc = createScene({ preset: 'night', sunAzimuth: 90, sunElevation: 20, sunIntensity: 4.0, ambientIntensity: 0, backgroundColor: '#000000', bloomStrength: 0, vignette: 0 });
    const rgba = new Uint8Array(4 * 4 * 4);
    for (let y = 0; y < 4; y++) for (let x = 0; x < 4; x++) {
      const o = (y * 4 + x) * 4, red = ((x + y) & 1) === 0;
      rgba[o] = red ? 255 : 0; rgba[o + 1] = red ? 0 : 255; rgba[o + 2] = 0; rgba[o + 3] = 255;
    }
    const texSrc = { rgba, width: 4, height: 4, srgb: false };
    const mTex = defineMaterial((c) => {
      const exact = c.loadTexture(c.vec2(0, 0), { texture: 'chk', level: 0 });
      const mip2 = c.sampleTexture(c.vec2(0.5, 0.5), { texture: 'chk', level: 2 });
      const fw = c.fwidth(c.uv.x).mul(400).clamp(0, 1);
      const col = c.select(c.uv.y.gt(0.66), exact.xyz, c.select(c.uv.y.gt(0.33), mip2.xyz, c.vec3(0, 0, fw)));
      return { color: col, roughness: 1 };
    }, { id: 'texOps', unlit: true, textures: { chk: { dimension: '2d', source: texSrc } } });
    const mWorld = defineMaterial((c) => ({
      color: [0.8, 0.8, 0.8], roughness: 0.9,
      normal: c.select(c.uv.y.gt(0.5), c.vec3(1, 0, 0), c.vec3(-1, 0, 0)),
    }), { id: 'worldN', normalSpace: 'world' });
    sc.add('pL', quad(1.1, 1.4), mTex, { pos: [-0.65, 0, 0] });
    sc.add('pR', quad(1.1, 1.4), mWorld, { pos: [0.65, 0, 0] });
    const r = await makeRun(
      sc,
      { preferredBackend, toneMapping: 'none', taa: false, msaa: 1, shadows: false, ssr: false, ssao: false },
      { eye: [0, 0, 2.3], target: [0, 0, 0], fovDeg: 40 },
      3,
      async (v) => {
        if (v.backend === 'webgpu') {
          const dev = v.renderer.device;
          const gpuTex = uploadTexture(dev, { data: rgba, width: 4, height: 4, format: 'rgba8unorm', mipmaps: true });
          v.setMaterialTextures('texOps', { chk: gpuTex });
        }
      },
    );
    return { backend: r.backend, errs: r.errs, warns: r.warns };
  },

  // WB-5 (GE-131 & GE-132): GPU surfaceBinding strand roots + per-CV pigment colors
  async wb5(phase) {
    document.getElementById('stage').style.width = '${WIDTH}px';
    document.getElementById('stage').style.height = '${HEIGHT}px';
    const isPig = phase === 'pigment';
    const sc = createScene({
      preset: 'night',
      sunAzimuth: 0,
      sunElevation: 45,
      sunIntensity: isPig ? 0 : 3.5,
      ambientIntensity: isPig ? 0.01 : 0.9,
      backgroundColor: '#080808', bloomStrength: 0, vignette: 0,
    });
    if (isPig) sc.addLight({ pos: [0, 0, -2.5], color: '#ffffff', intensity: 2.0, range: 20 });
    const skel = createSkeleton({ joints: [{ name: 'root', parent: -1, pos: [0, 0, 0] }] });
    const skinIndex = sc.addSkin(skel);
    const q = quad(0.4, 0.4);
    q.joints = new Uint16Array(4 * 4);
    q.weights = new Float32Array([1,0,0,0, 1,0,0,0, 1,0,0,0, 1,0,0,0]);
    sc.add('scalp', q, { id: 'dark', color: '#050505', roughness: 0.95 }, { pos: [-0.4, 0, -0.05], skinIndex });
    const stage = clearStage();
    const errs = [], warns = [];
    const ow = console.warn, oe = console.error;
    console.warn = (...a) => { warns.push(a.join(' ')); ow(...a); };
    console.error = (...a) => { errs.push(a.join(' ')); oe(...a); };
    try {
      const v = await mountViewer(stage, sc, { autoFrame: false, continuous: false, toneMapping: 'none', taa: false, msaa: 1, shadows: false, ssr: false, ssao: false });
      curViewer = v;
      v.setCamera({ eye: [0, 0, 2.2], target: [0, 0, 0], fovDeg: 40 }, { immediate: true });
      if (isPig) {
        const pos = new Float32Array([
          -0.45,-0.5,0.1, -0.45,-0.15,0.1, -0.45,0.2,0.1, -0.45,0.5,0.1,
           0.45,-0.5,0.1,  0.45,-0.15,0.1,  0.45,0.2,0.1,  0.45,0.5,0.1,
        ]);
        const cols = new Float32Array([
          1,0.02,0.02, 1,0.02,0.02, 1,0.02,0.02, 1,0.02,0.02,
          0.02,0.02,1, 0.02,0.02,1, 0.02,0.02,1, 0.02,0.02,1,
        ]);
        await v.addStrands('pig', {
          curvePositions: pos, curveOffsets: new Uint32Array([0, 4, 8]),
          rootRadius: 0.08, tipRadius: 0.08, minPixelWidth: 2,
          melanin: 0, melaninRedness: 0, absorption: [0.05, 0.05, 0.05], colorVariation: 0,
          cvColors: cols,
        });
      } else {
        const nStrands = 5, pos = new Float32Array(nStrands * 4 * 3), offs = new Uint32Array(nStrands + 1);
        const triIdx = new Uint32Array(nStrands), bary = new Float32Array(nStrands * 2);
        for (let s = 0; s < nStrands; s++) {
          offs[s] = s * 4;
          const dx = (s - 2) * 0.04;
          triIdx[s] = 0; bary[s * 2] = 0.33; bary[s * 2 + 1] = 0.33;
          for (let k = 0; k < 4; k++) {
            const o = (s * 4 + k) * 3;
            pos[o] = dx; pos[o + 1] = -0.35 + k * 0.25; pos[o + 2] = 0.08;
          }
        }
        offs[nStrands] = nStrands * 4;
        await v.addStrands('bound', {
          curvePositions: pos, curveOffsets: offs,
          rootRadius: 0.035, tipRadius: 0.035, minPixelWidth: 2,
          melanin: 0.05, absorption: [0.1, 0.1, 0.1], colorVariation: 0,
          surfaceBinding: { targetId: 'scalp', triangleIndices: triIdx, barycentrics: bary },
        });
        await v.whenReady();
        await v.advance(1 / 60);
        if (phase === 'moved') {
          v.updateSkinMatrices(skinIndex, transMat4(0.8, 0, 0)); // Move joint +0.8 m right -> ZERO updateStrands() calls!
        }
      }
      await v.whenReady();
      for (let i = 0; i < 3; i++) await v.advance(1 / 60);
      await v.getLastSubmissionPromise();
      const tel = v.getTelemetry();
      if (tel.uncapturedErrors > 0) errs.push('uncapturedErrors=' + tel.uncapturedErrors);
      return { backend: v.backend, preSkinActive: Boolean(v.renderer?._preSkinActive), bindDispatches: v.renderer?._strands?.surfaceBindDispatches ?? 0, errs, warns };
    } finally { console.warn = ow; console.error = oe; }
  },

  // WB-6 (G-04, G-05, G-06): Hardware timestamp ring 0-drop, cached VRAM ledger & getTimings(), Hi-Z meshlet readStats full scope
  async wb6() {
    document.getElementById('stage').style.width = '${WIDTH}px';
    document.getElementById('stage').style.height = '${HEIGHT}px';
    const sc = createScene({ preset: 'outdoor' });
    sc.add('floor', geom.bevelBox(10, 0.2, 10, 0.02), { color: '#666666', roughness: 0.8 }, { pos: [0, -0.1, 0] });
    const stage = clearStage();
    const errs = [], warns = [];
    const ow = console.warn, oe = console.error;
    console.warn = (...a) => { warns.push(a.join(' ')); ow(...a); };
    console.error = (...a) => { errs.push(a.join(' ')); oe(...a); };
    try {
      const v = await mountViewer(stage, sc, { autoFrame: false, continuous: false, timestampQueries: true, trackVram: true, taa: false, msaa: 1 });
      curViewer = v;
      v.setCamera({ eye: [0, 1.5, 4.5], target: [0, 0.5, 0], fovDeg: 45 }, { immediate: true });
      const rock = buildMeshletHierarchy(geom.sphere(0.8, 40, 28), { targetReduction: 0.5 });
      const rt = attachMeshletRuntime(v, { assets: rock, instances: [{ id: 'r1', pos: [0, 0.8, 0] }], occlusionCulling: true, enableStats: false });
      await rt.whenTexturesReady();
      await v.whenReady();
      for (let i = 0; i < 15; i++) {
        await v.advance(1 / 60);
        await v.getLastSubmissionPromise();
      }
      await new Promise((r) => setTimeout(r, 20));
      const timings = v.getTimings({ drain: true });
      const tel = v.getTelemetry();
      const st = await rt.readStats();
      rt.dispose();
      if (tel.uncapturedErrors > 0) errs.push('uncapturedErrors=' + tel.uncapturedErrors);
      return {
        backend: v.backend,
        tsSupported: Boolean(v.renderer?._tsProf),
        gpuFrameSpanMs: timings.gpuFrameSpanMs,
        gpuDroppedSamples: timings.gpuDroppedSamples,
        drainedSamples: timings.samples.length,
        vramLiveMB: tel.vramLedger?.liveMB ?? null,
        statsScope: st.statsScope,
        visibleClusters: st.visibleClusters,
        errs, warns,
      };
    } finally { console.warn = ow; console.error = oe; }
  },

  // WB-7 (G-09): Forward meshlet field parity with regular mesh across normal (tangent & world), clearcoatNormal, clearcoatIor, clearcoatRoughness
  async wb7(mode, useMeshlet) {
    document.getElementById('stage').style.width = '${WIDTH}px';
    document.getElementById('stage').style.height = '${HEIGHT}px';
    const isIor = mode === 'ior15' || mode === 'ior1333';
    const isRough = mode === 'cr002' || mode === 'cr015';
    const isNrm = mode === 'normalWorld' || mode === 'normalTan';
    const sc = createScene({
      preset: 'night',
      sunAzimuth: isNrm ? 40 : 0,
      sunElevation: isNrm ? 18 : 0,
      sunIntensity: isNrm ? 4.5 : 0,
      ambientIntensity: isNrm ? 0.005 : 0,
      backgroundColor: '#050505', bloomStrength: 0, vignette: 0,
    });
    if (mode === 'ccNormal') sc.addLight({ pos: [2.2, 0, 2.0], color: '#ffffff', intensity: 22.0, range: 20 });
    if (isIor) sc.addLight({ pos: [0, 0, 2.6], color: '#ffffff', intensity: 0.35, range: 20 });
    if (isRough) sc.addLight({ pos: [0, 0, 1.0], color: '#ffffff', intensity: 0.0005, range: 20 });
    let mat;
    if (mode === 'normalWorld') {
      mat = defineMaterial((c) => ({
        color: c.vec3(0.7, 0.7, 0.7), roughness: c.float(0.85), metallic: c.float(0),
        normal: c.select(c.uv.x.lt(0.5), c.vec3(0.6, 0.3, 0.74), c.vec3(-0.7, -0.4, 0.59)),
      }), { id: 'g09_nw', normalSpace: 'world', geometricAA: false });
    } else if (mode === 'normalTan') {
      mat = defineMaterial((c) => ({
        color: c.vec3(0.7, 0.7, 0.7), roughness: c.float(0.85), metallic: c.float(0),
        normal: c.select(c.uv.x.lt(0.5), c.vec3(0.6, 0.3, 0.74), c.vec3(-0.7, -0.4, 0.59)),
      }), { id: 'g09_nt', normalSpace: 'tangent', geometricAA: false });
    } else if (mode === 'ccNormal') {
      mat = defineMaterial((c) => ({
        color: c.vec3(0.0, 0.0, 0.0), roughness: c.float(0.95), metallic: c.float(0),
        clearcoat: c.float(1.0), clearcoatRoughness: c.float(0.15), clearcoatIor: c.float(1.5),
        clearcoatNormal: c.select(c.uv.x.lt(0.5), c.vec3(0.55, 0, 0.835), c.vec3(-0.55, 0, 0.835)),
      }), { id: 'g09_ccn', normalSpace: 'tangent', geometricAA: false });
    } else if (isIor) {
      const ior = mode === 'ior15' ? 1.5 : 1.333;
      mat = defineMaterial((c) => ({
        color: c.vec3(0.0, 0.0, 0.0), roughness: c.float(0.95), metallic: c.float(0),
        clearcoat: c.float(1.0), clearcoatRoughness: c.float(0.14), clearcoatIor: c.float(ior),
      }), { id: 'g09_' + mode, geometricAA: false });
    } else {
      const cr = mode === 'cr002' ? 0.02 : 0.05;
      mat = defineMaterial((c) => ({
        color: c.vec3(0.0, 0.0, 0.0), roughness: c.float(0.95), metallic: c.float(0),
        clearcoat: c.float(1.0), clearcoatRoughness: c.float(cr), clearcoatIor: c.float(1.5),
      }), { id: 'g09_' + mode, geometricAA: false });
    }
    // Build a dense flat grid facing +Z (+u = +X, +v = +Y) so meshlets & regular meshes share identical geometry
    const N = 8, pos = [], norm = [], uv = [], idx = [];
    for (let y = 0; y <= N; y++) {
      for (let x = 0; x <= N; x++) {
        const u = x / N, v = y / N;
        pos.push((u - 0.5) * 2.4, (v - 0.5) * 1.4, 0);
        norm.push(0, 0, 1);
        uv.push(u, v);
      }
    }
    for (let y = 0; y < N; y++) {
      for (let x = 0; x < N; x++) {
        const a = y * (N + 1) + x, b = a + 1, c = a + N + 1, d = c + 1;
        idx.push(a, b, d, a, d, c);
      }
    }
    const gridMesh = { positions: new Float32Array(pos), normals: new Float32Array(norm), uvs: new Float32Array(uv), indices: new Uint32Array(idx) };
    if (!useMeshlet) sc.add('plane', gridMesh, mat);
    const stage = clearStage();
    const errs = [], warns = [];
    const ow = console.warn, oe = console.error;
    console.warn = (...a) => { warns.push(a.join(' ')); ow(...a); };
    console.error = (...a) => { errs.push(a.join(' ')); oe(...a); };
    try {
      const v = await mountViewer(stage, sc, { autoFrame: false, continuous: false, toneMapping: 'none', taa: false, msaa: 1, shadows: false, ssr: false, ssao: false });
      curViewer = v;
      v.setCamera({ eye: [0, 0, isRough ? 3.0 : (mode === 'ccNormal' ? 2.3 : 2.6)], target: [0, 0, 0], fovDeg: isRough ? 4 : (mode === 'ccNormal' ? 40 : 45) }, { immediate: true });
      if (useMeshlet) {
        const asset = buildMeshletHierarchy(gridMesh, { forceJs: true });
        curRt = attachMeshletRuntime(v, { assets: asset, instances: [{ id: 'ml', pos: [0, 0, 0], materialIndex: 0 }], materials: [mat], visBuffer: false, castShadow: false, enableLodCut: false });
        await new Promise((r) => setTimeout(r, 40));
      }
      await v.whenReady();
      for (let i = 0; i < 3; i++) await v.advance(1 / 60);
      await v.getLastSubmissionPromise();
      const tel = v.getTelemetry();
      if (tel.uncapturedErrors > 0) errs.push('uncapturedErrors=' + tel.uncapturedErrors);
      return { backend: v.backend, errs, warns };
    } finally { console.warn = ow; console.error = oe; }
  },

  // WB-8 (Astra E-03 & E-04): live RTX 3060 GPU per-view meshlet selection + custom-pass draw (zero u_frame) + LIGHTING_HELPERS_WGSL
  async wb8() {
    const sc = createScene({ preset: 'night', sunIntensity: 0, ambientIntensity: 0, backgroundColor: '#000000', bloomStrength: 0, vignette: 0 });
    const stage = clearStage();
    const errs = [], warns = [];
    const ow = console.warn, oe = console.error;
    console.warn = (...a) => { warns.push(a.join(' ')); ow(...a); };
    console.error = (...a) => { errs.push(a.join(' ')); oe(...a); };
    const createdTex = [], createdBuf = [];
    try {
      const v = await mountViewer(stage, sc, { autoFrame: false, continuous: false, taa: false, msaa: 1, shadows: false, ssr: false, ssao: false });
      curViewer = v;
      await v.whenReady();
      const device = v.renderer.device, queue = device.queue;
      const asset = buildMeshletHierarchy(geom.sphere(1.2, 24, 16), { maxTrisPerMeshlet: 64 });
      // Boulder sits at z = +6 (BEHIND main camera at z = 0 looking along -Z, IN FRONT of mirror & under sun shadow!)
      curRt = attachMeshletRuntime(v, {
        id: 'e03_rtx',
        assets: asset,
        instances: [{ id: 'wet_boulder', pos: [0, 1.2, 6.0] }],
        visBuffer: false,
        castShadow: false,
      });
      await curRt.whenTexturesReady();
      await v.advance(1 / 60);
      await v.getLastSubmissionPromise();

      // Custom WGSL importing BOTH standalone LIGHTING_HELPERS_WGSL (E-04) & MESHLET_VIEW_UNPACK_WGSL (E-03) with ZERO u_frame!
      const customWgsl = [
        'struct CustomViewUniform { viewProj: mat4x4f, camPos: vec4f, lightDir: vec4f, tint: vec4f };',
        '@group(0) @binding(0) var<uniform> u_view: CustomViewUniform;',
        LIGHTING_HELPERS_WGSL,
        MESHLET_VIEW_UNPACK_WGSL,
        'struct VsOut { @builtin(position) clip: vec4f, @location(0) wp: vec3f, @location(1) wn: vec3f };',
        '@vertex fn vs_custom(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {',
        '  let vert = g4UnpackMeshletVertex(vi, ii);',
        '  if (!vert.valid) { return VsOut(vec4f(0.0, 0.0, 2.0, 1.0), vec3f(), vec3f(0.0, 1.0, 0.0)); }',
        '  return VsOut(u_view.viewProj * vec4f(vert.worldPos, 1.0), vert.worldPos, vert.worldNorm);',
        '}',
        '@fragment fn fs_custom(i: VsOut) -> @location(0) vec4f {',
        '  let N = safeNormalize(i.wn, vec3f(0.0, 1.0, 0.0));',
        '  let V = safeNormalize(u_view.camPos.xyz - i.wp, vec3f(0.0, 0.0, 1.0));',
        '  let L = safeNormalize(u_view.lightDir.xyz, vec3f(0.0, 1.0, 0.0));',
        '  let H = safeNormalize(V + L, N);',
        '  let nv = max(dot(N, V), 1e-4);',
        '  let nl = max(dot(N, L), 0.0);',
        '  let nh = max(dot(N, H), 0.0);',
        '  let vh = max(dot(V, H), 0.0);',
        '  let a = 0.22;',
        '  let F = fSch(vh, vec3f(0.04));',
        '  let spec = dGgx(nh, a) * vGgx(nv, nl, a) * F * (1.0 + 0.0 * gSqrt(nv, a * a));',
        '  let diff = (vec3f(1.0) - F) * u_view.tint.rgb * INV_PI;',
        '  let col = (diff + spec) * nl * 2.5 + u_view.tint.rgb * 0.12;',
        '  return vec4f(clamp(col, vec3f(0.0), vec3f(1.0)), 1.0);',
        '}',
      ].join('\\n');
      if (customWgsl.includes('u_frame')) throw new Error('customWgsl unexpectedly contains u_frame');

      const mainView = curRt.createViewSelection({ id: 'wb8_main', maxVisible: 1024 });
      const mirrorView = curRt.createViewSelection({ id: 'wb8_mirror', maxVisible: 1024 });
      const shadowView = curRt.createViewSelection({ id: 'wb8_shadow', maxVisible: 1024 });
      try {
        const mod = device.createShaderModule({ code: customWgsl });
        const bgl0 = device.createBindGroupLayout({
          entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } }],
        });
        const geomBgl = mirrorView.getBindings().geometryBindGroupLayout;
        const pipeLayout = device.createPipelineLayout({ bindGroupLayouts: [bgl0, geomBgl] });
        const makePipe = (depthCompare) => device.createRenderPipeline({
          layout: pipeLayout,
          vertex: { module: mod, entryPoint: 'vs_custom' },
          fragment: { module: mod, entryPoint: 'fs_custom', targets: [{ format: 'rgba8unorm' }] },
          primitive: { topology: 'triangle-list', cullMode: 'back' },
          depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare },
        });
        const pipeRevZ = makePipe('greater-equal');
        const pipeOrtho = makePipe('less');

        const S = 64;
        const mainCam = { eye: [0, 2, 0], target: [0, 1.2, -10], fovDeg: 50, near: 0.1, far: 100 };
        const mirrorCam = { eye: [0, 2, 0], target: [0, 1.2, 6], fovDeg: 50, near: 0.1, far: 100 };
        const mainVp = mat4.multiply(mat4.perspectiveReversedZ((50 * Math.PI) / 180, 1, 0.1, 100), mat4.lookAt(mainCam.eye, mainCam.target, [0, 1, 0]));
        const mirrorVp = mat4.multiply(mat4.perspectiveReversedZ((50 * Math.PI) / 180, 1, 0.1, 100), mat4.lookAt(mirrorCam.eye, mirrorCam.target, [0, 1, 0]));
        const shadowVp = mat4.multiply(mat4.ortho01(-3, 3, -3, 3, 0.1, 30), mat4.lookAt([0, 12, 6], [0, 1.2, 6], [0, 0, -1]));
        const shadowCam = { eye: [0, 12, 6], target: [0, 1.2, 6], viewProj: shadowVp, orthographic: true };

        const makeViewTarget = (vp, eye, tint) => {
          const uBuf = device.createBuffer({ size: 112, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
          createdBuf.push(uBuf);
          const f = new Float32Array(28);
          f.set(vp, 0);
          f.set([...eye, 1], 16);
          f.set([0.4, 0.8, -0.45, 1], 20);
          f.set([...tint, 1], 24);
          queue.writeBuffer(uBuf, 0, f);
          const bg0 = device.createBindGroup({ layout: bgl0, entries: [{ binding: 0, resource: { buffer: uBuf } }] });
          const color = device.createTexture({ size: [S, S, 1], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
          const depth = device.createTexture({ size: [S, S, 1], format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT });
          const read = device.createBuffer({ size: S * S * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
          createdTex.push(color, depth);
          createdBuf.push(read);
          return { bg0, color, depth, read };
        };

        const tMain = makeViewTarget(mainVp, mainCam.eye, [0.9, 0.2, 0.2]);
        const tMirror = makeViewTarget(mirrorVp, mirrorCam.eye, [0.2, 0.75, 0.95]);
        const tShadow = makeViewTarget(shadowVp, shadowCam.eye, [0.85, 0.85, 0.25]);

        const enc = device.createCommandEncoder();
        // 1. Select all 3 views independently in one encoder
        mainView.encodeSelect(enc, mainCam, { width: S, height: S, errorThresholdPx: 1.5 });
        mirrorView.encodeSelect(enc, mirrorCam, { width: S, height: S, errorThresholdPx: 1.5 });
        shadowView.encodeSelect(enc, shadowCam, { width: S, height: S, orthographic: true, cullPass: 'shadow' });

        // 2. Render each view with its own pipeline & @group(0) bindings
        const renderOne = (view, tgt, pipe, depthClear) => {
          const rp = enc.beginRenderPass({
            colorAttachments: [{ view: tgt.color.createView(), clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
            depthStencilAttachment: { view: tgt.depth.createView(), depthClearValue: depthClear, depthLoadOp: 'clear', depthStoreOp: 'store' },
          });
          view.encodeDraw(rp, { pipeline: pipe, bindGroups: { 0: tgt.bg0 }, geometryGroupIndex: 1 });
          rp.end();
          enc.copyTextureToBuffer({ texture: tgt.color }, { buffer: tgt.read, bytesPerRow: S * 4 }, [S, S, 1]);
        };
        renderOne(mainView, tMain, pipeRevZ, 0.0);
        renderOne(mirrorView, tMirror, pipeRevZ, 0.0);
        renderOne(shadowView, tShadow, pipeOrtho, 1.0);
        queue.submit([enc.finish()]);
        await queue.onSubmittedWorkDone();

        const countLit = async (buf) => {
          await buf.mapAsync(GPUMapMode.READ);
          const px = new Uint8Array(buf.getMappedRange());
          let lit = 0, maxL = 0;
          for (let i = 0; i < px.length; i += 4) {
            const l = 0.2126 * px[i] + 0.7152 * px[i + 1] + 0.0722 * px[i + 2];
            if (l > 8) lit++;
            if (l > maxL) maxL = l;
          }
          buf.unmap();
          return { lit, maxL: +maxL.toFixed(1) };
        };
        const sMain = await countLit(tMain.read);
        const sMirror = await countLit(tMirror.read);
        const sShadow = await countLit(tShadow.read);
        const tel = v.getTelemetry();
        if (tel.uncapturedErrors > 0) errs.push('uncapturedErrors=' + tel.uncapturedErrors);
        return { backend: v.backend, main: sMain, mirror: sMirror, shadow: sShadow, errs, warns };
      } finally {
        mainView.dispose();
        mirrorView.dispose();
        shadowView.dispose();
        for (const t of createdTex) t.destroy();
        for (const b of createdBuf) b.destroy();
      }
    } finally { console.warn = ow; console.error = oe; }
  },

  // WB-9 (Astra E-05): selectionOnly: true -> 0 automatic scene draws, independent main/mirror/light views, survives setMsaaCount(4 -> 1) with stable layout & zero VRAM leaks!
  async wb9() {
    const sc = createScene({ preset: 'night', sunIntensity: 0, ambientIntensity: 0, backgroundColor: '#000000', bloomStrength: 0, vignette: 0 });
    const stage = clearStage();
    const errs = [], warns = [];
    const ow = console.warn, oe = console.error;
    console.warn = (...a) => { warns.push(a.join(' ')); ow(...a); };
    console.error = (...a) => { errs.push(a.join(' ')); oe(...a); };
    const createdTex = [], createdBuf = [];
    try {
      const v = await mountViewer(stage, sc, { autoFrame: false, continuous: false, toneMapping: 'none', taa: false, msaa: 1, shadows: false, ssr: false, ssao: false, trackVram: true });
      curViewer = v;
      v.setCamera({ eye: [0, 0, 4.5], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
      await v.whenReady();
      await v.advance(1 / 60);
      await v.getLastSubmissionPromise();
      const device = v.renderer.device, queue = device.queue;
      const asset = buildMeshletHierarchy(geom.sphere(1.2, 24, 16), { maxTrisPerMeshlet: 64 });
      const baseSnap = v.getTelemetry().vramLedger ?? { liveBytes: 0, byLabel: [] };
      const baseVram = baseSnap.liveBytes;
      const baseByLabel = new Map((baseSnap.byLabel ?? []).map((e) => [e.label, e.bytes]));

      // Attach right in front of the main camera with selectionOnly: true -> normal frame MUST stay pure black!
      curRt = attachMeshletRuntime(v, {
        id: 'e05_rtx',
        assets: asset,
        instances: [{ id: 'craft', pos: [0, 0, 0] }],
        selectionOnly: true,
        visBuffer: true,
        castShadow: true,
      });
      await curRt.whenTexturesReady();
      await v.advance(1 / 60);
      await v.getLastSubmissionPromise();
      const st = curRt.getState();

      const customWgsl = [
        'struct U { vp: mat4x4f, tint: vec4f };',
        '@group(0) @binding(0) var<uniform> u: U;',
        LIGHTING_HELPERS_WGSL,
        MESHLET_VIEW_UNPACK_WGSL,
        'struct V { @builtin(position) clip: vec4f, @location(0) wn: vec3f };',
        '@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> V {',
        '  let vert = g4UnpackMeshletVertex(vi, ii);',
        '  if (!vert.valid) { return V(vec4f(0.0, 0.0, 2.0, 1.0), vec3f(0.0, 1.0, 0.0)); }',
        '  return V(u.vp * vec4f(vert.worldPos, 1.0), vert.worldNorm);',
        '}',
        '@fragment fn fs(i: V) -> @location(0) vec4f {',
        '  let N = safeNormalize(i.wn, vec3f(0.0, 1.0, 0.0));',
        '  let L = safeNormalize(vec3f(0.3, 0.7, 0.6), vec3f(0.0, 1.0, 0.0));',
        '  return vec4f(u.tint.rgb * (0.25 + 0.75 * max(dot(N, L), 0.0)), 1.0);',
        '}',
      ].join('\\n');

      const mainView = curRt.createViewSelection({ id: 'wb9_main', maxVisible: 1024 });
      const mirrorView = curRt.createViewSelection({ id: 'wb9_mirror', maxVisible: 1024 });
      const lightView = curRt.createViewSelection({ id: 'wb9_light', maxVisible: 1024 });
      try {
        const mod = device.createShaderModule({ code: customWgsl });
        const bgl0 = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } }] });
        const geomBgl = mainView.getBindings().geometryBindGroupLayout;
        const pipeLayout = device.createPipelineLayout({ bindGroupLayouts: [bgl0, geomBgl] });
        const mkPipe = (depthCompare) => device.createRenderPipeline({
          layout: pipeLayout,
          vertex: { module: mod, entryPoint: 'vs' },
          fragment: { module: mod, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
          primitive: { topology: 'triangle-list', cullMode: 'back' },
          depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare },
        });
        const pipeRevZ = mkPipe('greater-equal');
        const pipeOrtho = mkPipe('less');

        const S = 64;
        const mainCam = { eye: [0, 0, 5], target: [0, 0, 0], fovDeg: 45, near: 0.1, far: 100 };
        const mirrorCam = { eye: [0, -3, 4], target: [0, 0, 0], fovDeg: 50, near: 0.1, far: 100 };
        const mainVp = mat4.multiply(mat4.perspectiveReversedZ((45 * Math.PI) / 180, 1, 0.1, 100), mat4.lookAt(mainCam.eye, mainCam.target, [0, 1, 0]));
        const mirrorVp = mat4.multiply(mat4.perspectiveReversedZ((50 * Math.PI) / 180, 1, 0.1, 100), mat4.lookAt(mirrorCam.eye, mirrorCam.target, [0, 1, 0]));
        const lightVp = mat4.multiply(mat4.ortho01(-3, 3, -3, 3, 0.1, 30), mat4.lookAt([0, 10, 0.1], [0, 0, 0], [0, 0, -1]));
        const lightCam = { eye: [0, 10, 0.1], target: [0, 0, 0], viewProj: lightVp, orthographic: true };

        const mkTgt = (vp, tint) => {
          const uBuf = device.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
          const f = new Float32Array(20); f.set(vp, 0); f.set([...tint, 1], 16); queue.writeBuffer(uBuf, 0, f);
          const bg0 = device.createBindGroup({ layout: bgl0, entries: [{ binding: 0, resource: { buffer: uBuf } }] });
          const color = device.createTexture({ size: [S, S, 1], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
          const depth = device.createTexture({ size: [S, S, 1], format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT });
          const read = device.createBuffer({ size: S * S * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
          createdBuf.push(uBuf, read); createdTex.push(color, depth);
          return { bg0, color, depth, read };
        };
        const tMain = mkTgt(mainVp, [0.95, 0.25, 0.25]);
        const tMirror = mkTgt(mirrorVp, [0.25, 0.85, 0.95]);
        const tLight = mkTgt(lightVp, [0.95, 0.9, 0.25]);

        const run3 = async () => {
          const enc = device.createCommandEncoder();
          mainView.encodeSelect(enc, mainCam, { width: S, height: S });
          mirrorView.encodeSelect(enc, mirrorCam, { width: S, height: S });
          lightView.encodeSelect(enc, lightCam, { width: S, height: S, orthographic: true, cullPass: 'shadow' });
          for (const [vw, tgt, pipe, dc] of [[mainView, tMain, pipeRevZ, 0.0], [mirrorView, tMirror, pipeRevZ, 0.0], [lightView, tLight, pipeOrtho, 1.0]]) {
            const rp = enc.beginRenderPass({
              colorAttachments: [{ view: tgt.color.createView(), clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
              depthStencilAttachment: { view: tgt.depth.createView(), depthClearValue: dc, depthLoadOp: 'clear', depthStoreOp: 'store' },
            });
            vw.encodeDraw(rp, { pipeline: pipe, bindGroups: { 0: tgt.bg0 }, geometryGroupIndex: 1 });
            rp.end();
            enc.copyTextureToBuffer({ texture: tgt.color }, { buffer: tgt.read, bytesPerRow: S * 4 }, [S, S, 1]);
          }
          queue.submit([enc.finish()]);
          await queue.onSubmittedWorkDone();
          const count = async (buf) => {
            await buf.mapAsync(GPUMapMode.READ);
            const px = new Uint8Array(buf.getMappedRange());
            let lit = 0; for (let i = 0; i < px.length; i += 4) if (px[i] + px[i + 1] + px[i + 2] > 24) lit++;
            buf.unmap();
            return lit;
          };
          return { main: await count(tMain.read), mirror: await count(tMirror.read), light: await count(tLight.read) };
        };

        const beforeMsaa = await run3();
        // Switch MSAA 1x -> 4x, verify normal frame stays empty AND all 3 manual views keep working with existing pipelines!
        v.setMsaaCount(4);
        await v.advance(1 / 60);
        await v.getLastSubmissionPromise();
        const layoutStable4x = mainView.getBindings().geometryBindGroupLayout === geomBgl;
        const afterMsaa4x = await run3();

        // Switch MSAA 4x -> 1x, verify normal frame stays empty AND all 3 manual views keep working!
        v.setMsaaCount(1);
        await v.advance(1 / 60);
        await v.getLastSubmissionPromise();
        const afterMsaa1x = await run3();
        window.__wb9Clean = async () => {
          mainView.dispose(); mirrorView.dispose(); lightView.dispose();
          for (const t of createdTex) t.destroy();
          for (const b of createdBuf) b.destroy();
          createdTex.length = 0; createdBuf.length = 0;
          curRt.dispose(); curRt = null;
          await v.advance(1 / 60);
          await v.getLastSubmissionPromise();
          const tel = v.getTelemetry();
          const afterSnap = tel.vramLedger ?? { liveBytes: 0, byLabel: [] };
          const deltaByLabel = {};
          for (const e of (afterSnap.byLabel ?? [])) {
            const d = e.bytes - (baseByLabel.get(e.label) ?? 0);
            if (d !== 0) deltaByLabel[e.label] = d;
          }
          return { vramDeltaBytes: afterSnap.liveBytes - baseVram, deltaByLabel, uncapturedErrors: tel.uncapturedErrors };
        };
        const tel = v.getTelemetry();
        if (tel.uncapturedErrors > 0) errs.push('uncapturedErrors=' + tel.uncapturedErrors);
        return {
          backend: v.backend,
          selectionOnly: st.selectionOnly,
          renderPath: st.renderPath,
          visBufferActive: st.visBufferActive,
          beforeMsaa,
          afterMsaa4x,
          afterMsaa1x,
          layoutStable4x,
          errs, warns,
        };
      } catch (e) {
        try { mainView.dispose(); } catch {}
        try { mirrorView.dispose(); } catch {}
        try { lightView.dispose(); } catch {}
        for (const t of createdTex) try { t.destroy(); } catch {}
        for (const b of createdBuf) try { b.destroy(); } catch {}
        throw e;
      }
    } finally { console.warn = ow; console.error = oe; }
  },
};
window.__ready = true;
</script></body></html>`;

const srv = await serve({ pages: { '/__waveb.html': PROBE_HTML } });
const summary = [];
let allPass = true;
const record = (name, pass, details) => {
  if (!pass) allPass = false;
  summary.push({ name, pass, details });
  console.log(`${pass ? 'PASS' : 'FAIL'} ${name} ${JSON.stringify(details)}`);
};

let chrome = null;
try {
  chrome = await openChrome({ width: WIDTH, height: HEIGHT, dpr: 1, requireHardware: true, uncapped: true, gpuLock: true, lockLabel: 'wave-b-gpu-rtx' });
  await chrome.goto(srv.url + '__waveb.html', 'window.__ready === true', 30000);

  // WB-1 (GE-111)
  {
    const r = await chrome.evaluate('window.__wb.wb1()');
    const p = Buffer.from(await chrome.screenshot(), 'base64');
    const leftThin = regionStats(p, 160, 120, 290, 240);
    const rightThick = regionStats(p, 350, 120, 480, 240);
    const ok = r.backend === 'webgpu' && (leftThin.r - rightThick.r) > 60 && r.errs.length === 0 && r.warns.length === 0;
    record('WB-1 (GE-111 field thickness)', ok, { leftThinR: leftThin.r, rightThickR: rightThick.r, deltaR: +(leftThin.r - rightThick.r).toFixed(2), errs: r.errs, warns: r.warns });
  }

  // WB-2 (GE-112 + GE-028 + studio coat live average)
  {
    const rP15 = await chrome.evaluate("window.__wb.wb2('plain15')");
    const pP15 = regionStats(Buffer.from(await chrome.screenshot(), 'base64'), 290, 150, 350, 210);
    const rP13 = await chrome.evaluate("window.__wb.wb2('plain1333')");
    const pP13 = regionStats(Buffer.from(await chrome.screenshot(), 'base64'), 290, 150, 350, 210);

    const rF15 = await chrome.evaluate("window.__wb.wb2('fieldIor15')");
    const pF15 = regionStats(Buffer.from(await chrome.screenshot(), 'base64'), 290, 150, 350, 210);
    const rF13 = await chrome.evaluate("window.__wb.wb2('fieldIor1333')");
    const pF13 = regionStats(Buffer.from(await chrome.screenshot(), 'base64'), 290, 150, 350, 210);

    const r002 = await chrome.evaluate("window.__wb.wb2('r002')");
    const pk002 = regionStats(Buffer.from(await chrome.screenshot(), 'base64'), 305, 165, 335, 195);
    const r005 = await chrome.evaluate("window.__wb.wb2('r005')");
    const pk005 = regionStats(Buffer.from(await chrome.screenshot(), 'base64'), 305, 165, 335, 195);

    const rSC = await chrome.evaluate("window.__wb.wb2('studioCoat')");
    const pSC = Buffer.from(await chrome.screenshot(), 'base64');
    const scBall = regionStats(pSC, 165, 65, 198, 98);

    const errs = [...rP15.errs, ...rP13.errs, ...rF15.errs, ...rF13.errs, ...r002.errs, ...r005.errs, ...rSC.errs];
    const warns = [...rP15.warns, ...rP13.warns, ...rF15.warns, ...rF13.warns, ...r002.warns, ...r005.warns, ...rSC.warns];
    const ok = pP15.luma > pP13.luma * 1.25 && pF15.luma > pF13.luma * 1.25 && Math.abs(pP15.luma - pF15.luma) < 0.5 && pk002.maxL > pk005.maxL + 20 && errs.length === 0 && warns.length === 0;
    record('WB-2 (GE-112 clearcoatIor & GE-028 r=0.02)', ok, {
      plainIor15: pP15.luma, plainIor1333: pP13.luma,
      fieldIor15: pF15.luma, fieldIor1333: pF13.luma,
      maxL_r002: pk002.maxL, maxL_r005: pk005.maxL,
      studioCoatRgb: [scBall.r, scBall.g, scBall.b],
      errs, warns,
    });
  }

  // WB-3 (GE-136 clearcoatNormal field + clearcoatNormalTexture)
  {
    const rF = await chrome.evaluate("window.__wb.wb3('field')");
    const pF = Buffer.from(await chrome.screenshot(), 'base64');
    const fL = regionStats(pF, 170, 120, 290, 240);
    const fR = regionStats(pF, 350, 120, 470, 240);

    const rT = await chrome.evaluate("window.__wb.wb3('tex')");
    const pT = Buffer.from(await chrome.screenshot(), 'base64');
    const tL = regionStats(pT, 170, 120, 290, 240);
    const tR = regionStats(pT, 350, 120, 470, 240);

    const errs = [...rF.errs, ...rT.errs], warns = [...rF.warns, ...rT.warns];
    const ok = fL.luma > fR.luma + 30 && tL.luma > tR.luma + 30 && errs.length === 0 && warns.length === 0;
    record('WB-3 (GE-136 clearcoatNormal + tex)', ok, {
      fieldTiltL: fL.luma, fieldTiltR: fR.luma,
      texTiltL: tL.luma, texTiltR: tR.luma,
      fDiag: { fields: rF.fields, traits: rF.traits, drawPipes: rF.drawPipes, matNormStr: rF.matNormStr },
      errs, warns,
    });
  }

  // WB-4 (GE-114, GE-145, GE-138, GE-137 on BOTH WebGPU and WebGL 2!)
  for (const backend of ['webgpu', 'webgl2']) {
    const r = await chrome.evaluate(`window.__wb.wb4('${backend}')`);
    const p = Buffer.from(await chrome.screenshot(), 'base64');
    const loadTop = regionStats(p, 175, 100, 265, 128);
    const mipMid = regionStats(p, 175, 165, 265, 195);
    const fwBot = regionStats(p, 175, 225, 265, 255);
    const wTop = regionStats(p, 375, 115, 465, 165);
    const wBot = regionStats(p, 375, 195, 465, 245);
    const ok = r.backend === backend
      && loadTop.r > 235 && loadTop.g < 15
      && mipMid.r > 120 && mipMid.g > 120 && mipMid.b < 20
      && fwBot.b > 30
      && wTop.luma > wBot.luma + 80
      && r.errs.length === 0 && r.warns.length === 0;
    record(`WB-4 (${backend}: loadTex/level/fwidth/worldN)`, ok, {
      backend: r.backend,
      loadTop: [loadTop.r, loadTop.g, loadTop.b],
      mipMid: [mipMid.r, mipMid.g, mipMid.b],
      fwBotB: fwBot.b,
      worldLit: wTop.luma, worldDark: wBot.luma,
      errs: r.errs, warns: r.warns,
    });
  }

  // WB-5 (GE-131 surfaceBinding + GE-132 cvColors)
  {
    const rRest = await chrome.evaluate("window.__wb.wb5('rest')");
    const pRest = Buffer.from(await chrome.screenshot(), 'base64');
    const restLeft = regionStats(pRest, 180, 120, 280, 240);
    const restRight = regionStats(pRest, 360, 120, 460, 240);

    const rMoved = await chrome.evaluate("window.__wb.wb5('moved')");
    const pMoved = Buffer.from(await chrome.screenshot(), 'base64');
    const movLeft = regionStats(pMoved, 180, 120, 280, 240);
    const movRight = regionStats(pMoved, 360, 120, 460, 240);

    const rPig = await chrome.evaluate("window.__wb.wb5('pigment')");
    const pPig = Buffer.from(await chrome.screenshot(), 'base64');
    const pigL = regionStats(pPig, 200, 130, 270, 230);
    const pigR = regionStats(pPig, 370, 130, 440, 230);

    const errs = [...rRest.errs, ...rMoved.errs, ...rPig.errs];
    const warns = [...rRest.warns, ...rMoved.warns, ...rPig.warns];
    const okBind = restLeft.maxL > restRight.maxL + 20 && movRight.maxL > movLeft.maxL + 20;
    const okPig = pigL.maxR > pigL.maxB + 30 && pigR.maxB > pigR.maxR + 30;
    record('WB-5 (GE-131 surfaceBinding & GE-132 cvColors)', okBind && okPig && errs.length === 0 && warns.length === 0, {
      preSkinActive: rMoved.preSkinActive, bindDispatches: rMoved.bindDispatches,
      restL: restLeft.maxL, restR: restRight.maxL,
      movL: movLeft.maxL, movR: movRight.maxL,
      pigLMaxRgb: [pigL.maxR, pigL.maxG, pigL.maxB],
      pigRMaxRgb: [pigR.maxR, pigR.maxG, pigR.maxB],
      errs, warns,
    });
  }

  // WB-6 (G-04, G-05, G-06 live hardware telemetry & Hi-Z meshlet readStats)
  {
    const r = await chrome.evaluate('window.__wb.wb6()');
    const okTs = !r.tsSupported || (r.gpuDroppedSamples === 0 && r.gpuFrameSpanMs > 0 && r.drainedSamples > 0);
    const ok = r.backend === 'webgpu' && okTs && r.vramLiveMB > 0 && r.statsScope === 'full' && r.visibleClusters > 0 && r.errs.length === 0 && r.warns.length === 0;
    record('WB-6 (G-04/G-05/G-06 live timestamps, ledger, Hi-Z stats)', ok, r);
  }

  // WB-7 (G-09 live RTX 3060 parity: forward meshlet vs regular mesh on normal, clearcoatNormal, clearcoatIor, clearcoatRoughness)
  {
    const runPair = async (mode, boxL, boxR) => {
      const rReg = await chrome.evaluate(`window.__wb.wb7('${mode}', false)`);
      const pReg = Buffer.from(await chrome.screenshot(), 'base64');
      const rMl = await chrome.evaluate(`window.__wb.wb7('${mode}', true)`);
      const pMl = Buffer.from(await chrome.screenshot(), 'base64');
      return {
        regL: regionStats(pReg, ...boxL), regR: boxR ? regionStats(pReg, ...boxR) : null,
        mlL: regionStats(pMl, ...boxL), mlR: boxR ? regionStats(pMl, ...boxR) : null,
        errs: [...rReg.errs, ...rMl.errs], warns: [...rReg.warns, ...rMl.warns],
      };
    };
    const nw = await runPair('normalWorld', [170, 120, 290, 240], [350, 120, 470, 240]);
    const nt = await runPair('normalTan', [170, 120, 290, 240], [350, 120, 470, 240]);
    const ccn = await runPair('ccNormal', [170, 120, 290, 240], [350, 120, 470, 240]);
    const ior15 = await runPair('ior15', [290, 150, 350, 210]);
    const ior13 = await runPair('ior1333', [290, 150, 350, 210]);
    const cr02 = await runPair('cr002', [305, 165, 335, 195]);
    const cr15 = await runPair('cr015', [305, 165, 335, 195]);
    const errs = [...nw.errs, ...nt.errs, ...ccn.errs, ...ior15.errs, ...ior13.errs, ...cr02.errs, ...cr15.errs];
    const warns = [...nw.warns, ...nt.warns, ...ccn.warns, ...ior15.warns, ...ior13.warns, ...cr02.warns, ...cr15.warns];
    const near = (a, b, tol = 2.0) => Math.abs(a - b) <= tol;
    const ok = nw.mlL.luma > nw.mlR.luma + 40 && near(nw.mlL.luma, nw.regL.luma) && near(nw.mlR.luma, nw.regR.luma)
      && nt.mlL.luma > nt.mlR.luma + 40 && near(nt.mlL.luma, nt.regL.luma) && near(nt.mlR.luma, nt.regR.luma)
      && ccn.mlL.luma > ccn.mlR.luma + 30 && near(ccn.mlL.luma, ccn.regL.luma) && near(ccn.mlR.luma, ccn.regR.luma)
      && ior15.mlL.luma > ior13.mlL.luma * 1.25 && near(ior15.mlL.luma, ior15.regL.luma) && near(ior13.mlL.luma, ior13.regL.luma)
      && cr02.mlL.maxL > cr15.mlL.maxL + 20 && near(cr02.mlL.maxL, cr02.regL.maxL, 4.0) && near(cr15.mlL.maxL, cr15.regL.maxL, 4.0)
      && errs.length === 0 && warns.length === 0;
    record('WB-7 (G-09 forward meshlet == regular mesh: normal/ccNormal/ccIor/ccRough)', ok, {
      normalWorld: { reg: [nw.regL.luma, nw.regR.luma], ml: [nw.mlL.luma, nw.mlR.luma] },
      normalTan: { reg: [nt.regL.luma, nt.regR.luma], ml: [nt.mlL.luma, nt.mlR.luma] },
      ccNormal: { reg: [ccn.regL.luma, ccn.regR.luma], ml: [ccn.mlL.luma, ccn.mlR.luma] },
      ccIor: { reg: [ior15.regL.luma, ior13.regL.luma], ml: [ior15.mlL.luma, ior13.mlL.luma] },
      ccRoughMaxL: { reg: [cr02.regL.maxL, cr15.regL.maxL], ml: [cr02.mlL.maxL, cr15.mlL.maxL] },
      errs, warns,
    });
  }

  // WB-8 (Astra E-03 & E-04 live RTX 3060: out-of-main-view boulder visible in mirror & shadow using MESHLET_VIEW_UNPACK_WGSL + LIGHTING_HELPERS_WGSL with ZERO u_frame!)
  {
    const r = await chrome.evaluate('window.__wb.wb8()');
    const ok = r.backend === 'webgpu'
      && r.main.lit === 0
      && r.mirror.lit > 300 && r.mirror.maxL > 80
      && r.shadow.lit > 300 && r.shadow.maxL > 80
      && r.errs.length === 0 && r.warns.length === 0;
    record('WB-8 (Astra E-03 per-view meshlet & E-04 LIGHTING_HELPERS_WGSL)', ok, r);
  }

  // WB-9 (Astra E-05 live RTX 3060: selectionOnly: true -> 0 automatic canvas pixels while attached, manual main/mirror/light views survive setMsaaCount(1->4->1) & dispose with 0 VRAM leak!)
  {
    const r = await chrome.evaluate('window.__wb.wb9()');
    const canvasShot = Buffer.from(await chrome.screenshot(), 'base64');
    const center = regionStats(canvasShot, 220, 100, 420, 260);
    const clean = await chrome.evaluate('window.__wb9Clean()');
    const ok = r.backend === 'webgpu'
      && r.selectionOnly === true
      && r.renderPath === 'selection-only'
      && r.visBufferActive === false
      && center.maxL === 0
      && r.layoutStable4x === true
      && r.beforeMsaa.main > 300 && r.beforeMsaa.mirror > 300 && r.beforeMsaa.light > 300
      && r.afterMsaa4x.main === r.beforeMsaa.main && r.afterMsaa4x.mirror === r.beforeMsaa.mirror && r.afterMsaa4x.light === r.beforeMsaa.light
      && r.afterMsaa1x.main === r.beforeMsaa.main && r.afterMsaa1x.mirror === r.beforeMsaa.mirror && r.afterMsaa1x.light === r.beforeMsaa.light
      && clean.vramDeltaBytes <= 0 && clean.uncapturedErrors === 0
      && r.errs.length === 0 && r.warns.length === 0;
    record('WB-9 (Astra E-05 selectionOnly: 0 auto draw, MSAA 1x->4x->1x, 0 leak)', ok, { ...r, canvasMaxL: center.maxL, ...clean });
  }

  const cdpLogs = chrome.logs.slice();
  record('CDP-LOGS', cdpLogs.length === 0, { logs: cdpLogs });
} finally {
  if (chrome) await chrome.close();
  await srv.close();
}

console.log(`WAVE_B_RTX_ALL_PASS=${allPass} (${summary.filter((s) => s.pass).length}/${summary.length})`);
if (!allPass) process.exit(1);
