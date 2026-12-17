#!/usr/bin/env node
// Wave A (v1.6.1) Live RTX 3060 Hardware GPU Verification Runner (Probes WA-1 through WA-8)
// Runs real hardware Chrome (WebGPU + WebGL 2) sequentially under the shared GPU mutex (`scripts/chrome.mjs`).
// Proves every Wave A GPU/WebGL2 fix via real hardware pixel readbacks (0 Dawn/Tint/GLSL errors):
//   WA-1 (GE-108): Unlit 0.18 grey (exposure 1.0 & 0.1) on WebGPU & WebGL 2: 'none' ~118, 'pbr-neutral' ~104, 'agx' ~127
//   WA-2 (GE-109, GE-153): Multi-group setMaterialTextures (white -> green), setUniform(objectId) (-> red), scene.add([matA, matB])
//   WA-3 (GE-135): Unlit defineMaterial uv.x gradient with blending 'additive', 'premultiplied', and depthTest: false
//   WA-4 (GE-026, GE-054): 4-tex defineMaterial + LightExt (layerMask light) + active addStrands DOM in BOTH orderings
//   WA-5 (GE-117): Spot light (range 15, 45° incidence, castShadow) with 2 cm gap occluder casts crisp dark shadow
//   WA-6 (GE-100, GE-110, GE-048): Backlit thin skin occluder + backlit spot thin vs thick; thick sphere back point stays dark; 90° ridge clean crease
//   WA-7 (GE-129, GE-141, GE-142, GE-130, GE-143): All 5 strand probes (35 um radius preserved, 6x sub-pixel accumulation, 0.5 mm tilted card, 48-frame TAA, 4x MSAA smooth coverage)
//   WA-8 (GE-101): Live WebGL 2 defineMaterial sampling 2d-array layer 1 + 3d texture slice 1 with 0 GL errors
//
// Usage:
//   node test/wave-a-gpu-rtx.mjs                 run all 8 probes on real hardware RTX 3060
//   node test/wave-a-gpu-rtx.mjs --only WA-1,WA-7  run a subset of probes

import { inflateSync } from 'node:zlib';
import { openChrome, option, serve } from '../scripts/chrome.mjs';

const ONLY_ARG = option('--only', '');
const ONLY = ONLY_ARG ? new Set(ONLY_ARG.split(',').map((s) => s.trim().toUpperCase()).filter(Boolean)) : null;
const WIDTH = 640;
const HEIGHT = 360;

// ---------------------------------------------------------------------------
// Zero-dependency PNG RGBA decoder (filter types 0..4, 8-bit RGB/RGBA/Gray)
// ---------------------------------------------------------------------------
const PNG_SIG = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

function paeth(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  return pa <= pb && pa <= pc ? a : (pb <= pc ? b : c);
}

function decodePngRgba(bytes) {
  if (bytes.byteLength < 33) throw new Error('Invalid PNG: truncated header');
  for (let i = 0; i < 8; i++) if (bytes[i] !== PNG_SIG[i]) throw new Error('Invalid PNG: bad signature');
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let width = 0, height = 0, bitDepth = 0, colorType = 0;
  const idats = [];
  let off = 8;
  while (off + 8 <= bytes.byteLength) {
    const len = dv.getUint32(off, false);
    const type = String.fromCharCode(bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]);
    const start = off + 8;
    const end = start + len;
    if (end + 4 > bytes.byteLength) throw new Error(`Invalid PNG: truncated ${type} chunk`);
    if (type === 'IHDR') {
      width = dv.getUint32(start, false);
      height = dv.getUint32(start + 4, false);
      bitDepth = bytes[start + 8];
      colorType = bytes[start + 9];
    } else if (type === 'IDAT') {
      idats.push(bytes.subarray(start, end));
    } else if (type === 'IEND') {
      break;
    }
    off = end + 4;
  }
  if (!(width > 0 && height > 0) || bitDepth !== 8) throw new Error(`Unsupported PNG: ${width}x${height} bitDepth=${bitDepth}`);
  const ch = colorType === 6 ? 4 : colorType === 2 ? 3 : colorType === 4 ? 2 : colorType === 0 ? 1 : 0;
  if (!ch) throw new Error(`Unsupported PNG colorType=${colorType}`);
  const totalLen = idats.reduce((s, a) => s + a.byteLength, 0);
  const comp = new Uint8Array(totalLen);
  let p = 0;
  for (const c of idats) { comp.set(c, p); p += c.byteLength; }
  const stride = width * ch;
  const raw = inflateSync(comp, { maxOutputLength: (stride + 1) * height + 64 });
  const recon = new Uint8Array(stride * height);
  for (let y = 0; y < height; y++) {
    const f = raw[y * (stride + 1)];
    const srcRow = y * (stride + 1) + 1;
    const dstRow = y * stride;
    const prevRow = (y - 1) * stride;
    for (let x = 0; x < stride; x++) {
      const v = raw[srcRow + x];
      const a = x >= ch ? recon[dstRow + x - ch] : 0;
      const b = y > 0 ? recon[prevRow + x] : 0;
      const c = (x >= ch && y > 0) ? recon[prevRow + x - ch] : 0;
      let u = v;
      if (f === 1) u = (v + a) & 255;
      else if (f === 2) u = (v + b) & 255;
      else if (f === 3) u = (v + ((a + b) >> 1)) & 255;
      else if (f === 4) u = (v + paeth(a, b, c)) & 255;
      recon[dstRow + x] = u;
    }
  }
  const rgba = new Uint8Array(width * height * 4);
  for (let i = 0, s = 0, d = 0; i < width * height; i++, s += ch, d += 4) {
    if (ch === 4) { rgba[d] = recon[s]; rgba[d + 1] = recon[s + 1]; rgba[d + 2] = recon[s + 2]; rgba[d + 3] = recon[s + 3]; }
    else if (ch === 3) { rgba[d] = recon[s]; rgba[d + 1] = recon[s + 1]; rgba[d + 2] = recon[s + 2]; rgba[d + 3] = 255; }
    else if (ch === 2) { rgba[d] = rgba[d + 1] = rgba[d + 2] = recon[s]; rgba[d + 3] = recon[s + 1]; }
    else { rgba[d] = rgba[d + 1] = rgba[d + 2] = recon[s]; rgba[d + 3] = 255; }
  }
  return { width, height, rgba };
}

function regionStats(buf, x0, y0, x1, y1) {
  const a = decodePngRgba(buf);
  const rx0 = Math.max(0, x0), ry0 = Math.max(0, y0);
  const rx1 = Math.min(a.width, x1), ry1 = Math.min(a.height, y1);
  let r = 0, g = 0, b = 0, sumLuma = 0, maxLuma = 0, minLuma = 255, n = 0;
  for (let y = ry0; y < ry1; y++) {
    for (let x = rx0; x < rx1; x++) {
      const i = (y * a.width + x) * 4;
      const cr = a.rgba[i], cg = a.rgba[i + 1], cb = a.rgba[i + 2];
      const l = 0.2126 * cr + 0.7152 * cg + 0.0722 * cb;
      r += cr; g += cg; b += cb; sumLuma += l;
      if (l > maxLuma) maxLuma = l;
      if (l < minLuma) minLuma = l;
      n++;
    }
  }
  const inv = 1 / Math.max(1, n);
  return {
    r: +(r * inv).toFixed(2),
    g: +(g * inv).toFixed(2),
    b: +(b * inv).toFixed(2),
    luma: +(sumLuma * inv).toFixed(2),
    minLuma: +minLuma.toFixed(2),
    maxLuma: +maxLuma.toFixed(2),
  };
}

function darkeningStats(bufRef, bufStrands, x0, y0, x1, y1) {
  const a = decodePngRgba(bufRef);
  const b = decodePngRgba(bufStrands);
  const rx0 = Math.max(0, x0), ry0 = Math.max(0, y0);
  const rx1 = Math.min(a.width, x1), ry1 = Math.min(a.height, y1);
  let sumDark = 0, maxDark = 0, activePx = 0, rowsActive = 0;
  const rowDarks = [];
  for (let y = ry0; y < ry1; y++) {
    let rowSum = 0;
    for (let x = rx0; x < rx1; x++) {
      const i = (y * a.width + x) * 4;
      const la = 0.2126 * a.rgba[i] + 0.7152 * a.rgba[i + 1] + 0.0722 * a.rgba[i + 2];
      const lb = 0.2126 * b.rgba[i] + 0.7152 * b.rgba[i + 1] + 0.0722 * b.rgba[i + 2];
      const d = Math.max(0, la - lb);
      sumDark += d;
      rowSum += d;
      if (d > maxDark) maxDark = d;
      if (d >= 2) activePx++;
    }
    rowDarks.push(rowSum);
    if (rowSum >= 2) rowsActive++;
  }
  const meanRow = rowDarks.length ? sumDark / rowDarks.length : 0;
  let sqVar = 0, zeroRows = 0;
  for (const rs of rowDarks) {
    sqVar += (rs - meanRow) ** 2;
    if (rs < 1) zeroRows++;
  }
  const rowCv = meanRow > 1e-4 ? Math.sqrt(sqVar / Math.max(1, rowDarks.length)) / meanRow : 99;
  return {
    sumDark: +sumDark.toFixed(1),
    maxDark: +maxDark.toFixed(1),
    activePx,
    rowsActive,
    totalRows: rowDarks.length,
    zeroRows,
    rowCv: +rowCv.toFixed(3),
  };
}

function ridgeCreaseStats(bufOff, bufOn, xStart, xEnd, y0, y1) {
  const a = decodePngRgba(bufOff);
  const b = decodePngRgba(bufOn);
  const cols = [];
  let maxRedDiff = 0, maxColDiffX = -1, meanRedDiff = 0, count = 0;
  for (let x = xStart; x <= xEnd; x++) {
    let drSum = 0, dgSum = 0, dbSum = 0, rOnSum = 0, n = 0;
    for (let y = y0; y < y1; y++) {
      const i = (y * a.width + x) * 4;
      drSum += b.rgba[i] - a.rgba[i];
      dgSum += b.rgba[i + 1] - a.rgba[i + 1];
      dbSum += b.rgba[i + 2] - a.rgba[i + 2];
      rOnSum += b.rgba[i];
      n++;
    }
    const dr = drSum / Math.max(1, n);
    const dg = dgSum / Math.max(1, n);
    const db = dbSum / Math.max(1, n);
    const rOn = rOnSum / Math.max(1, n);
    if (dr > maxRedDiff) { maxRedDiff = dr; maxColDiffX = x; }
    meanRedDiff += Math.max(0, dr);
    count++;
    if (x === xStart || x === xStart + 2 || x === xStart + 5 || x === xStart + 10 || x === xEnd) {
      cols.push({ x, dr: +dr.toFixed(2), dg: +dg.toFixed(2), db: +db.toFixed(2), rOn: +rOn.toFixed(1) });
    }
  }
  return {
    maxRedDiff: +maxRedDiff.toFixed(2),
    maxColDiffX,
    meanRedDiff: +(meanRedDiff / Math.max(1, count)).toFixed(2),
    sampleCols: cols,
  };
}

// ---------------------------------------------------------------------------
// Browser Hardware Harness HTML
// ---------------------------------------------------------------------------
const WAVEA_HTML = `<!doctype html>
<html><head><meta charset="utf-8"><link rel="icon" href="data:,">
<style>html,body,#vp{margin:0;width:${WIDTH}px;height:${HEIGHT}px;overflow:hidden;background:#000;}</style></head>
<body><div id="vp"></div>
<script type="module">
import { createScene, defineMaterial, geom } from '/src/index.mjs';
import { mountViewer } from '/src/viewer/index.mjs';

const vp = document.getElementById('vp');
let v = null;
const errs = [];
const warns = [];
const origErr = console.error.bind(console);
const origWarn = console.warn.bind(console);
console.error = (...a) => { errs.push(a.map(String).join(' ').slice(0, 600)); origErr(...a); };
console.warn = (...a) => { warns.push(a.map(String).join(' ').slice(0, 600)); origWarn(...a); };

function hook(vw) {
  const dev = vw?.renderer?.device;
  if (!dev || dev.__wah) return;
  dev.__wah = true;
  dev.addEventListener('uncapturederror', (e) => errs.push('uncaptured: ' + (e?.error?.message || e?.error)));
}

function dispose() {
  if (v) { try { v.dispose(); } catch { /* disposed */ } v = null; }
  vp.innerHTML = '';
}
function resetLogs() { errs.length = 0; warns.length = 0; }
const waitRaf = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));

function makeQuad(w = 2, h = 2, opts = {}) {
  const hw = w / 2, hh = h / 2;
  const cx = opts.cx ?? 0, cy = opts.cy ?? 0, cz = opts.cz ?? 0;
  const quad = {
    positions: new Float32Array([cx - hw, cy - hh, cz, cx + hw, cy - hh, cz, cx + hw, cy + hh, cz, cx - hw, cy + hh, cz]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]),
    uvs: new Float32Array([0, 1, 1, 1, 1, 0, 0, 0]),
    uvs1: new Float32Array([0, 1, 1, 1, 1, 0, 0, 0]),
    tangents: new Float32Array([1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1]),
    indices: new Uint16Array([0, 1, 2, 0, 2, 3]),
  };
  if (opts.thickness !== undefined) {
    quad.attributes = new Float32Array([
      0, 1, 0, opts.thickness,
      0, 1, 0, opts.thickness,
      0, 1, 0, opts.thickness,
      0, 1, 0, opts.thickness,
    ]);
  }
  return quad;
}

function makeTwoGroupQuad(w = 2.6, h = 1.8, opts = {}) {
  const hw = w / 2, hh = h / 2;
  const positions = new Float32Array([
    -hw, -hh, 0,  -0.05, -hh, 0,  -0.05, hh, 0,  -hw, hh, 0,
     0.05, -hh, 0,  hw,  -hh, 0,   hw,   hh, 0,   0.05, hh, 0,
  ]);
  const normals = new Float32Array([
    0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1,
    0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1,
  ]);
  const uvs = new Float32Array([0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0]);
  const indices = new Uint16Array([0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]);
  const groups = opts.withMatIdx
    ? [{ start: 0, count: 6, id: 'g_left', materialIndex: 0 }, { start: 6, count: 6, id: 'g_right', materialIndex: 1 }]
    : [{ start: 0, count: 6, id: 'g_left' }, { start: 6, count: 6, id: 'g_right' }];
  return { positions, normals, uvs, indices, groups };
}

function makeSolidGpuTex(dev, rgba) {
  const tex = dev.createTexture({
    size: [2, 2, 1],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  const data = new Uint8Array(16);
  for (let i = 0; i < 4; i++) data.set(rgba, i * 4);
  dev.queue.writeTexture({ texture: tex }, data, { bytesPerRow: 8, rowsPerImage: 2 }, [2, 2, 1]);
  return { tex, view: tex.createView() };
}

function makeSingleVerticalStrand(x, y0, y1, z, pts, radius) {
  const curvePositions = new Float32Array(pts * 3);
  const curveRadii = new Float32Array(pts);
  const curveOffsets = new Uint32Array([0, pts]);
  for (let k = 0; k < pts; k++) {
    const t = k / (pts - 1);
    curvePositions[k * 3] = x;
    curvePositions[k * 3 + 1] = y1 - (y1 - y0) * t;
    curvePositions[k * 3 + 2] = z;
    curveRadii[k] = radius;
  }
  return { curvePositions, curveRadii, curveOffsets };
}

function makeOverlappingStrands(count, x, y0, y1, zBase, pts, radius) {
  const total = count * pts;
  const curvePositions = new Float32Array(total * 3);
  const curveRadii = new Float32Array(total);
  const curveOffsets = new Uint32Array(count + 1);
  let p = 0;
  for (let s = 0; s < count; s++) {
    curveOffsets[s] = p;
    const z = zBase + s * 0.0001;
    for (let k = 0; k < pts; k++) {
      const t = k / (pts - 1);
      curvePositions[p * 3] = x;
      curvePositions[p * 3 + 1] = y1 - (y1 - y0) * t;
      curvePositions[p * 3 + 2] = z;
      curveRadii[p] = radius;
      p++;
    }
  }
  curveOffsets[count] = p;
  return { curvePositions, curveRadii, curveOffsets };
}

window.__wa = {
  // -------------------------------------------------------------------------
  // WA-1 (GE-108): Unlit 0.18 grey on WebGPU & WebGL 2 across toneMapping & exposure
  // -------------------------------------------------------------------------
  async wa1(backend, toneMapping, exposure) {
    dispose(); resetLogs();
    const sc = createScene({
      preset: 'studio', exposure, vignette: 0, bloomStrength: 0,
      sunIntensity: 0, ambientIntensity: 0, shadowStrength: 0, softboxes: [],
    });
    sc.add('grey18', makeQuad(3.0, 2.4), sc.addMaterial({
      color: [0.18, 0.18, 0.18], unlit: true,
    }), { pos: [0, 0, 0], castShadow: false, receiveShadow: false });
    v = await mountViewer(vp, sc, {
      preferredBackend: backend, strictBackend: true, quality: 'high',
      toneMapping, msaa: 1, ssao: false, ssgi: false, shadows: false, continuous: false, autoFrame: false,
    });
    hook(v);
    v.setAutoRender?.(false);
    v.setCamera({ eye: [0, 0, 3.2], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
    await v.whenReady();
    for (let i = 0; i < 3; i++) await v.advance(1 / 60, { waitGpu: true });
    if (v.renderer?.render) v.renderer.render(v.getCamera(), 0, { force: true });
    await waitRaf();
    const glErr = v.backend === 'webgl2' ? v.renderer.gl.getError() : 0;
    return { backend: v.backend, toneMapping, exposure, glErr, errs: errs.slice(), warns: warns.slice() };
  },

  // -------------------------------------------------------------------------
  // WA-2 (GE-109, GE-153): Multi-group setMaterialTextures, setUniform(objId), scene.add([matA, matB])
  // -------------------------------------------------------------------------
  async wa2(stage) {
    if (stage === 'init') {
      dispose(); resetLogs();
      const mat = defineMaterial((b) => {
        const useRed = b.uniform('useRed', 'f32', 0.0);
        const texCol = b.sampleTexture(b.uv, { texture: 'uTex' });
        const red = b.vec3(1.0, 0.0, 0.0);
        const col = b.mix(b.vec3(texCol.x, texCol.y, texCol.z), red, useRed);
        return { color: col, roughness: 0.5 };
      }, {
        id: 'wa2_mg_mat',
        unlit: true,
        textures: { uTex: { dimension: '2d', width: 1, height: 1, rgba: new Uint8Array([255, 255, 255, 255]) } },
      });
      const sc = createScene({ preset: 'studio', exposure: 1, vignette: 0, bloomStrength: 0, sunIntensity: 0, ambientIntensity: 0, softboxes: [] });
      sc.add('grp_quad', makeTwoGroupQuad(2.6, 1.8, { withMatIdx: false }), mat, { pos: [0, 0, 0] });
      v = await mountViewer(vp, sc, {
        preferredBackend: 'webgpu', strictBackend: true, quality: 'high',
        toneMapping: 'none', msaa: 1, ssao: false, ssgi: false, shadows: false, continuous: false, autoFrame: false,
      });
      hook(v);
      v.setAutoRender?.(false);
      v.setCamera({ eye: [0, 0, 3.8], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
      await v.whenReady();
      for (let i = 0; i < 3; i++) await v.advance(1 / 60, { waitGpu: true });
      await waitRaf();
      return { errs: errs.slice(), warns: warns.slice() };
    }
    if (stage === 'greenTex') {
      resetLogs();
      const gt = makeSolidGpuTex(v.renderer.device, [0, 255, 0, 255]);
      window.__wa2Tex = gt.tex;
      const ok = v.renderer.setMaterialTextures('grp_quad', { uTex: gt.view });
      await v.whenReady();
      for (let i = 0; i < 3; i++) await v.advance(1 / 60, { waitGpu: true });
      await waitRaf();
      return { ok, errs: errs.slice(), warns: warns.slice() };
    }
    if (stage === 'redUniform') {
      resetLogs();
      const ok = v.renderer.setUniform('grp_quad', 'useRed', 1.0);
      await v.whenReady();
      for (let i = 0; i < 3; i++) await v.advance(1 / 60, { waitGpu: true });
      await waitRaf();
      try { window.__wa2Tex?.destroy?.(); } catch { /* gone */ }
      return { ok, errs: errs.slice(), warns: warns.slice() };
    }
    if (stage === 'matArray') {
      dispose(); resetLogs();
      const sc = createScene({ preset: 'studio', exposure: 1, vignette: 0, bloomStrength: 0, sunIntensity: 0, ambientIntensity: 0, softboxes: [] });
      const mRed = sc.addMaterial({ id: 'wa2_arr_red', color: [1, 0, 0], unlit: true });
      const mBlue = sc.addMaterial({ id: 'wa2_arr_blue', color: [0, 0, 1], unlit: true });
      sc.add('arr_quad', makeTwoGroupQuad(2.6, 1.8, { withMatIdx: true }), [mRed, mBlue], { pos: [0, 0, 0] });
      v = await mountViewer(vp, sc, {
        preferredBackend: 'webgpu', strictBackend: true, quality: 'high',
        toneMapping: 'none', msaa: 1, ssao: false, ssgi: false, shadows: false, continuous: false, autoFrame: false,
      });
      hook(v);
      v.setAutoRender?.(false);
      v.setCamera({ eye: [0, 0, 3.8], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
      await v.whenReady();
      for (let i = 0; i < 3; i++) await v.advance(1 / 60, { waitGpu: true });
      await waitRaf();
      return { errs: errs.slice(), warns: warns.slice() };
    }
    return { errs: ['bad wa2 stage'], warns: [] };
  },

  // -------------------------------------------------------------------------
  // WA-3 (GE-135): Unlit defineMaterial uv.x gradient with additive, premultiplied, depthTest: false
  // -------------------------------------------------------------------------
  async wa3(mode) {
    dispose(); resetLogs();
    const sc = createScene({ preset: 'studio', exposure: 1, vignette: 0, bloomStrength: 0, sunIntensity: 0, ambientIntensity: 0, softboxes: [] });
    sc.add('bg', makeQuad(12, 8), sc.addMaterial({ color: [0.04, 0.04, 0.06], unlit: true }), { pos: [0, 0, -1.5] });
    if (mode === 'noDepth') {
      // Opaque occluder placed STRICTLY IN FRONT of our depthTest:false quad to verify it renders on top!
      sc.add('occluder', makeQuad(3.6, 2.6), sc.addMaterial({ color: [0.15, 0.15, 0.15], unlit: true }), { pos: [0, 0, 0.6] });
    }
    const matOpts = mode === 'additive'
      ? { id: 'wa3_add', unlit: true, blending: 'additive', doubleSided: true }
      : mode === 'premultiplied'
        ? { id: 'wa3_pre', unlit: true, blending: 'premultiplied', doubleSided: true }
        : { id: 'wa3_nodepth', unlit: true, depthTest: false, doubleSided: true };
    const gradMat = defineMaterial((b) => ({
      color: b.vec3(b.uv.x, b.float(0.05), b.float(1.0).sub(b.uv.x)),
      opacity: b.float(0.85),
    }), matOpts);
    sc.add('grad_quad', makeQuad(2.6, 1.8), gradMat, { pos: [0, 0, 0] });
    v = await mountViewer(vp, sc, {
      preferredBackend: 'webgpu', strictBackend: true, quality: 'high',
      toneMapping: 'none', msaa: 1, ssao: false, ssgi: false, shadows: false, continuous: false, autoFrame: false,
    });
    hook(v);
    v.setAutoRender?.(false);
    v.setCamera({ eye: [0, 0, 3.8], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
    await v.whenReady();
    for (let i = 0; i < 3; i++) await v.advance(1 / 60, { waitGpu: true });
    await waitRaf();
    return { mode, errs: errs.slice(), warns: warns.slice() };
  },

  // -------------------------------------------------------------------------
  // WA-4 (GE-026, GE-054): 4-tex defineMaterial + LightExt (layerMask light) + active addStrands DOM in BOTH orderings
  // -------------------------------------------------------------------------
  async wa4(order) {
    dispose(); resetLogs();
    const make4TexMat = () => defineMaterial((b) => {
      const c0 = b.sampleTexture(b.uv, { texture: 't0' });
      const c1 = b.sampleTexture(b.uv, { texture: 't1' });
      const c2 = b.sampleTexture(b.uv, { texture: 't2' });
      const c3 = b.sampleTexture(b.uv, { texture: 't3' });
      return {
        color: b.vec3(c0.x.mul(c3.x), c1.y.mul(c3.x), c2.z.mul(c3.x)),
        roughness: 0.5,
      };
    }, {
      id: 'wa4_4tex_' + order,
      unlit: true,
      textures: {
        t0: { dimension: '2d', width: 2, height: 2, rgba: new Uint8Array(16).map((_, i) => [215, 0, 0, 255][i & 3]) },
        t1: { dimension: '2d', width: 2, height: 2, rgba: new Uint8Array(16).map((_, i) => [0, 155, 0, 255][i & 3]) },
        t2: { dimension: '2d', width: 2, height: 2, rgba: new Uint8Array(16).map((_, i) => [0, 0, 95, 255][i & 3]) },
        t3: { dimension: '2d', width: 2, height: 2, rgba: new Uint8Array(16).fill(255) },
      },
    });
    const hair = makeOverlappingStrands(6, 1.5, -0.8, 0.8, 0.3, 6, 0.008);
    const sc = createScene({
      preset: 'studio', exposure: 1, vignette: 0, bloomStrength: 0,
      sunElevation: 35, sunAzimuth: 20, sunIntensity: 2.0, ambientIntensity: 0.2, shadowStrength: 0.9, softboxes: [],
    });
    if (order === 'matFirst') {
      sc.add('tex4_quad', makeQuad(2.0, 1.8), make4TexMat(), { pos: [-0.3, 0, 0], castShadow: false, receiveShadow: true });
    } else {
      sc.add('dummy', makeQuad(0.4, 0.4), sc.addMaterial({ color: [0.3, 0.3, 0.3] }), { pos: [2.5, 0, -1] });
      sc.addLight({ type: 'point', pos: [0, 0, 3], color: [1, 1, 1], intensity: 18, range: 12, layerMask: 1 });
    }
    v = await mountViewer(vp, sc, {
      preferredBackend: 'webgpu', strictBackend: true, quality: 'high',
      toneMapping: 'none', msaa: 1, ssao: false, ssgi: false, shadows: true, shadowSize: 512, continuous: false, autoFrame: false,
    });
    hook(v);
    v.setAutoRender?.(false);
    v.setCamera({ eye: [0, 0, 4.0], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
    await v.whenReady();
    const bind4GpuTex = (vw) => {
      const dev = vw.renderer.device;
      const t0 = makeSolidGpuTex(dev, [215, 0, 0, 255]);
      const t1 = makeSolidGpuTex(dev, [0, 155, 0, 255]);
      const t2 = makeSolidGpuTex(dev, [0, 0, 95, 255]);
      const t3 = makeSolidGpuTex(dev, [255, 255, 255, 255]);
      window.__wa4Texs = [t0.tex, t1.tex, t2.tex, t3.tex];
      return vw.renderer.setMaterialTextures('tex4_quad', { t0: t0.view, t1: t1.view, t2: t2.view, t3: t3.view });
    };
    let texBoundOk = false;
    if (order === 'matFirst') {
      texBoundOk = bind4GpuTex(v);
      await v.whenReady();
      for (let i = 0; i < 2; i++) await v.advance(1 / 60, { waitGpu: true });
      v.setLights([{ type: 'point', pos: [0, 0, 3], color: [1, 1, 1], intensity: 18, range: 12, layerMask: 1 }]);
      await v.addStrands('wa4_hair', { curvePositions: hair.curvePositions, curveRadii: hair.curveRadii, curveOffsets: hair.curveOffsets, color: [0.2, 0.15, 0.1], castShadow: true });
    } else {
      await v.addStrands('wa4_hair', { curvePositions: hair.curvePositions, curveRadii: hair.curveRadii, curveOffsets: hair.curveOffsets, color: [0.2, 0.15, 0.1], castShadow: true });
      await v.whenReady();
      for (let i = 0; i < 2; i++) await v.advance(1 / 60, { waitGpu: true });
      v.add({ id: 'tex4_quad', mesh: makeQuad(2.0, 1.8), material: make4TexMat(), pos: [-0.3, 0, 0], castShadow: false, receiveShadow: true });
      await v.whenReady();
      texBoundOk = bind4GpuTex(v);
    }
    await v.whenReady();
    for (let i = 0; i < 4; i++) await v.advance(1 / 60, { waitGpu: true });
    await waitRaf();
    const maxSampled = v.renderer.device?.limits?.maxSampledTexturesPerShaderStage ?? 0;
    for (const t of (window.__wa4Texs ?? [])) { try { t.destroy(); } catch { /* gone */ } }
    window.__wa4Texs = [];
    return { order, texBoundOk, maxSampled, errs: errs.slice(), warns: warns.slice() };
  },

  // -------------------------------------------------------------------------
  // WA-5 (GE-117): Spot light (range 15, 45° incidence, castShadow) with 2 cm gap occluder
  // -------------------------------------------------------------------------
  async wa5(withOccluder) {
    dispose(); resetLogs();
    const sc = createScene({
      preset: 'studio', exposure: 1, vignette: 0, bloomStrength: 0,
      sunIntensity: 0, ambientIntensity: 0.02, shadowStrength: 1.0, softboxes: [],
    });
    // Matte white receiver at z = 0
    sc.add('receiver', makeQuad(3.0, 2.0), sc.addMaterial({ color: [0.9, 0.9, 0.9], roughness: 0.85, metallic: 0 }), {
      pos: [0, 0, 0], castShadow: false, receiveShadow: true,
    });
    if (withOccluder) {
      // Occluder bar: width 0.22 m, height 1.0 m, thickness 0.08 m, centered at z = 0.06 -> back face at z = +0.02 (EXACT 2 cm gap!)
      // Placed at x = +0.24 so under 45° spot from (+2.2, 0, +2.2) its shadow falls cleanly at x ∈ [0.03..0.18] while camera views from [-0.35, 0, 1.4]!
      sc.add('occluder_2cm', geom.bevelBox(0.22, 1.0, 0.08, 0.002, 1), sc.addMaterial({ color: [0.06, 0.06, 0.08], roughness: 0.9 }), {
        pos: [0.24, 0, 0.06], castShadow: true, receiveShadow: false,
      });
    }
    // 45° incidence spot light (range 15, castShadow: true) pointing from (+2.2, 0, +2.2) to (0, 0, 0)
    sc.addLight({
      type: 'spot',
      pos: [2.2, 0.0, 2.2],
      dir: [-0.7071, 0.0, -0.7071],
      color: [1, 1, 1],
      intensity: 55,
      range: 15,
      innerCone: 0.45,
      outerCone: 0.72,
      castShadow: true,
    });
    v = await mountViewer(vp, sc, {
      preferredBackend: 'webgpu', strictBackend: true, quality: 'high',
      msaa: 1, ssao: false, ssgi: false, shadows: true, shadowSize: 1024, continuous: false, autoFrame: false,
    });
    hook(v);
    v.setAutoRender?.(false);
    v.setCamera({ eye: [-0.35, 0, 1.45], target: [0.05, 0, 0], fovDeg: 42 }, { immediate: true });
    await v.whenReady();
    for (let i = 0; i < 4; i++) await v.advance(1 / 60, { waitGpu: true });
    await waitRaf();
    return { withOccluder, errs: errs.slice(), warns: warns.slice() };
  },

  // -------------------------------------------------------------------------
  // WA-6 (GE-100, GE-110, GE-048): SSSS shadowed thin-tissue, thick back-point dark, 90° ridge clean crease
  // -------------------------------------------------------------------------
  async wa6(sub) {
    dispose(); resetLogs();
    if (sub === 'thinOpen' || sub === 'thinBlocked') {
      const sc = createScene({
        preset: 'studio', exposure: 1, vignette: 0, bloomStrength: 0,
        sunDir: [0, 0, -1], sunIntensity: 6.0, ambientIntensity: 0.01, shadowStrength: 1.0, softboxes: [],
      });
      sc.add('thin_skin', makeQuad(1.8, 1.8, { thickness: 0.05 }), sc.addMaterial({
        id: 'wa6_thin', color: [0.92, 0.65, 0.52], roughness: 0.45, metallic: 0,
        sss: 0.9, ssss: true, ssssRadius: 0.025, ssssStrength: 1.0, thickness: 0.05,
      }), { pos: [0, 0, 0], castShadow: false, receiveShadow: true });
      if (sub === 'thinBlocked') {
        sc.add('sun_blocker', geom.bevelBox(3.0, 3.0, 0.2, 0.01, 1), sc.addMaterial({ color: [0.05, 0.05, 0.05], roughness: 0.9 }), {
          pos: [0, 0, -1.2], castShadow: true, receiveShadow: false,
        });
      }
      v = await mountViewer(vp, sc, {
        preferredBackend: 'webgpu', strictBackend: true, quality: 'high',
        msaa: 1, ssao: false, ssgi: false, shadows: true, shadowSize: 1024, continuous: false, autoFrame: false,
      });
      hook(v); v.setAutoRender?.(false);
      v.setCamera({ eye: [0, 0, 3.6], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
      await v.whenReady();
      for (let i = 0; i < 4; i++) await v.advance(1 / 60, { waitGpu: true });
      await waitRaf();
      return { sub, errs: errs.slice(), warns: warns.slice() };
    }
    if (sub === 'spotThinVsThick') {
      const sc = createScene({
        preset: 'studio', exposure: 1, vignette: 0, bloomStrength: 0,
        sunIntensity: 0, ambientIntensity: 0.01, shadowStrength: 1.0, softboxes: [],
      });
      // Left quad: thin skin (attr.w = 0.05); Right quad: thick skin (attr.w = 1.0)
      sc.add('left_thin', makeQuad(1.2, 1.5, { thickness: 0.05 }), sc.addMaterial({
        id: 'wa6_sp_thin', color: [0.92, 0.65, 0.52], roughness: 0.45, sss: 0.9, ssss: true, ssssRadius: 0.025, ssssStrength: 1.0, thickness: 0.05,
      }), { pos: [-0.85, 0, 0], castShadow: false, receiveShadow: true });
      sc.add('right_thick', makeQuad(1.2, 1.5, { thickness: 1.0 }), sc.addMaterial({
        id: 'wa6_sp_thick', color: [0.92, 0.65, 0.52], roughness: 0.45, sss: 0.9, ssss: true, ssssRadius: 0.025, ssssStrength: 1.0, thickness: 1.0,
      }), { pos: [0.85, 0, 0], castShadow: false, receiveShadow: true });
      // Backlit castShadow spot light behind BOTH quads shining toward +Z
      sc.addLight({
        type: 'spot', pos: [0, 0, -2.5], dir: [0, 0, 1], color: [1, 0.95, 0.9],
        intensity: 85, range: 12, innerCone: 0.55, outerCone: 0.85, castShadow: true,
      });
      v = await mountViewer(vp, sc, {
        preferredBackend: 'webgpu', strictBackend: true, quality: 'high',
        msaa: 1, ssao: false, ssgi: false, shadows: true, shadowSize: 1024, continuous: false, autoFrame: false,
      });
      hook(v); v.setAutoRender?.(false);
      v.setCamera({ eye: [0, 0, 4.0], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
      await v.whenReady();
      for (let i = 0; i < 4; i++) await v.advance(1 / 60, { waitGpu: true });
      await waitRaf();
      return { sub, errs: errs.slice(), warns: warns.slice() };
    }
    if (sub === 'thickBackPoint' || sub === 'thickBackPointOff') {
      // GE-110: Thick opaque sphere with ssss:true, sss:0.8 under unshadowed back point light MUST match dark baseline (0 back-glow)!
      const sc = createScene({
        preset: 'studio', exposure: 1, vignette: 0, bloomStrength: 0,
        sunIntensity: 0, ambientIntensity: 0.0, shadowStrength: 0, softboxes: [],
      });
      sc.add('thick_sphere', geom.sphere(0.95, 48, 32), sc.addMaterial({
        id: 'wa6_thick_sph', color: [0.92, 0.68, 0.56], roughness: 0.45, metallic: 0,
        sss: 0.8, ssss: true, ssssRadius: 0.025, ssssStrength: 1.0,
      }), { pos: [0, 0, 0], castShadow: false, receiveShadow: false });
      if (sub === 'thickBackPoint') {
        sc.addLight({
          type: 'point', pos: [0, 0, -2.1], color: [1, 0.9, 0.85], intensity: 65, range: 12, castShadow: false,
        });
      }
      v = await mountViewer(vp, sc, {
        preferredBackend: 'webgpu', strictBackend: true, quality: 'high',
        msaa: 1, ssao: false, ssgi: false, shadows: false, continuous: false, autoFrame: false,
      });
      hook(v); v.setAutoRender?.(false);
      v.setCamera({ eye: [0, 0, 3.6], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
      await v.whenReady();
      for (let i = 0; i < 4; i++) await v.advance(1 / 60, { waitGpu: true });
      await waitRaf();
      return { sub, errs: errs.slice(), warns: warns.slice() };
    }
    if (sub === 'ridgeOff' || sub === 'ridgeOn') {
      // GE-048: 90° ridge with ssssRadius: 0.030 — left face lit by side sun, right face in dark self-shadow
      const s = Math.SQRT1_2; // 0.7071
      // Ridge apex at (x=0, z=+0.7), left face slopes to (x=-1.4, z=-0.7) with normal (-s,0,+s), right face slopes to (x=+1.4, z=-0.7) with normal (+s,0,+s)
      const ridgeMesh = {
        positions: new Float32Array([
          -1.4, -1.2, -0.7,  0, -1.2, 0.7,  0, 1.2, 0.7,  -1.4, 1.2, -0.7,
           0, -1.2, 0.7,  1.4, -1.2, -0.7,  1.4, 1.2, -0.7,  0, 1.2, 0.7,
        ]),
        normals: new Float32Array([
          -s, 0, s,  -s, 0, s,  -s, 0, s,  -s, 0, s,
           s, 0, s,   s, 0, s,   s, 0, s,   s, 0, s,
        ]),
        uvs: new Float32Array([0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0]),
        indices: new Uint16Array([0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]),
      };
      const sc = createScene({
        preset: 'studio', exposure: 1, vignette: 0, bloomStrength: 0,
        sunDir: [-0.90, 0.05, 0.43], sunIntensity: 5.5, ambientIntensity: 0.01, shadowStrength: 0, softboxes: [],
      });
      sc.add('ridge', ridgeMesh, sc.addMaterial({
        id: 'wa6_ridge_mat', color: [0.95, 0.68, 0.56], roughness: 0.55, metallic: 0,
        sss: 1.0, ssss: sub === 'ridgeOn', ssssRadius: 0.030, ssssStrength: 1.0,
      }), { pos: [0, 0, 0], castShadow: false, receiveShadow: false });
      v = await mountViewer(vp, sc, {
        preferredBackend: 'webgpu', strictBackend: true, quality: 'high',
        msaa: 1, ssao: false, ssgi: false, shadows: false, continuous: false, autoFrame: false,
      });
      hook(v); v.setAutoRender?.(false);
      v.setCamera({ eye: [0, 0, 3.6], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
      await v.whenReady();
      for (let i = 0; i < 4; i++) await v.advance(1 / 60, { waitGpu: true });
      await waitRaf();
      return { sub, errs: errs.slice(), warns: warns.slice() };
    }
    return { errs: ['bad wa6 sub'], warns: [] };
  },

  // -------------------------------------------------------------------------
  // WA-7 (GE-129, GE-141, GE-142, GE-130, GE-143): All 5 Strand Probes on RTX 3060
  // -------------------------------------------------------------------------
  async wa7(sub) {
    const setupCardScene = async (opts = {}) => {
      dispose(); resetLogs();
      const sc = createScene({
        preset: 'studio', exposure: 1, vignette: 0, bloomStrength: 0,
        sunDir: [0.3, 0.6, 0.74], sunIntensity: 1.5, ambientIntensity: 0.1, shadowStrength: 0, softboxes: [],
      });
      sc.add('white_card', makeQuad(opts.cardW ?? 2.4, opts.cardH ?? 2.0), sc.addMaterial({
        color: [0.95, 0.95, 0.95], unlit: true,
      }), { pos: [0, 0, opts.cardZ ?? -0.1], rot: [0, opts.cardRotY ?? 0, 0], castShadow: false, receiveShadow: false });
      v = await mountViewer(vp, sc, {
        preferredBackend: 'webgpu', strictBackend: true, quality: 'high',
        toneMapping: 'none', msaa: opts.msaa ?? 1, taa: Boolean(opts.taa),
        ssao: false, ssgi: false, shadows: false, continuous: false, autoFrame: false,
      });
      hook(v); v.setAutoRender?.(false);
      v.setCamera({ eye: [0, 0, opts.eyeZ ?? 1.2], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
      await v.whenReady();
    };

    // Baseline white card (no strands)
    if (sub === 'refFlat') {
      await setupCardScene({ eyeZ: 1.2, cardZ: -0.1 });
      for (let i = 0; i < 3; i++) await v.advance(1 / 60, { waitGpu: true });
      await waitRaf();
      return { sub, errs: errs.slice(), warns: warns.slice() };
    }
    // GE-129: 35 um radius preserved across updateStrands({ curvePositions }) without curveRadii
    if (sub === 'ge129Before') {
      await setupCardScene({ eyeZ: 0.75, cardZ: -0.1 });
      const s = makeSingleVerticalStrand(0, -0.25, 0.25, 0.0, 8, 0.000035);
      await v.addStrands('f129', {
        curvePositions: s.curvePositions, curveRadii: s.curveRadii, curveOffsets: s.curveOffsets,
        color: [0.01, 0.01, 0.01], roughness: 0.6, castShadow: false,
      });
      await v.whenReady();
      for (let i = 0; i < 3; i++) await v.advance(1 / 60, { waitGpu: true });
      await waitRaf();
      return { sub, errs: errs.slice(), warns: warns.slice() };
    }
    if (sub === 'ge129After') {
      resetLogs();
      // Update curvePositions ONLY (omitting curveRadii!) -> must keep 35 um, NOT explode to 500 um default!
      const s2 = makeSingleVerticalStrand(0.01, -0.25, 0.25, 0.0, 8, 0.000035);
      await v.updateStrands('f129', { curvePositions: s2.curvePositions });
      await v.whenReady();
      for (let i = 0; i < 3; i++) await v.advance(1 / 60, { waitGpu: true });
      await waitRaf();
      return { sub, errs: errs.slice(), warns: warns.slice() };
    }
    if (sub === 'ge129Ref') {
      await setupCardScene({ eyeZ: 0.75, cardZ: -0.1 });
      for (let i = 0; i < 3; i++) await v.advance(1 / 60, { waitGpu: true });
      await waitRaf();
      return { sub, errs: errs.slice(), warns: warns.slice() };
    }
    // GE-141: 1 sub-pixel fibre vs 6 overlapping fibres (must accumulate >= 3.0x darkening!)
    if (sub === 'ge141One' || sub === 'ge141Six') {
      await setupCardScene({ eyeZ: 1.2, cardZ: -0.1, msaa: 1, taa: false });
      const cnt = sub === 'ge141Six' ? 6 : 1;
      const s = makeOverlappingStrands(cnt, 0, -0.35, 0.35, 0.0, 8, 0.00018);
      await v.addStrands('f141', {
        curvePositions: s.curvePositions, curveRadii: s.curveRadii, curveOffsets: s.curveOffsets,
        color: [0.01, 0.01, 0.01], roughness: 0.6, castShadow: false,
      });
      await v.whenReady();
      for (let i = 0; i < 3; i++) await v.advance(1 / 60, { waitGpu: true });
      await waitRaf();
      return { sub, errs: errs.slice(), warns: warns.slice() };
    }
    // GE-142: Thin fibre 0.5 mm vs 3.0 mm in front of a 1.3 rad tilted card
    if (sub === 'ge142Ref' || sub === 'ge142_3mm' || sub === 'ge142_05mm') {
      await setupCardScene({ eyeZ: 1.2, cardZ: 0.0, cardRotY: 1.3, cardW: 3.0, cardH: 2.0 });
      if (sub !== 'ge142Ref') {
        const zOff = sub === 'ge142_3mm' ? 0.003 : 0.0005;
        const s = makeSingleVerticalStrand(0, -0.35, 0.35, zOff, 8, 0.00025);
        await v.addStrands('f142', {
          curvePositions: s.curvePositions, curveRadii: s.curveRadii, curveOffsets: s.curveOffsets,
          color: [0.01, 0.01, 0.01], roughness: 0.6, castShadow: false,
        });
      }
      await v.whenReady();
      for (let i = 0; i < 3; i++) await v.advance(1 / 60, { waitGpu: true });
      await waitRaf();
      return { sub, errs: errs.slice(), warns: warns.slice() };
    }
    // GE-130: Thin fibre without TAA vs 48-frame TAA (must preserve >= 0.75 coverage!)
    if (sub === 'ge130NoTaa' || sub === 'ge130Taa48') {
      const useTaa = sub === 'ge130Taa48';
      await setupCardScene({ eyeZ: 1.2, cardZ: -0.1, msaa: 1, taa: useTaa });
      const s = makeSingleVerticalStrand(0, -0.35, 0.35, 0.0, 8, 0.00028);
      await v.addStrands('f130', {
        curvePositions: s.curvePositions, curveRadii: s.curveRadii, curveOffsets: s.curveOffsets,
        color: [0.01, 0.01, 0.01], roughness: 0.6, castShadow: false,
      });
      await v.whenReady();
      const frames = useTaa ? 48 : 3;
      for (let i = 0; i < frames; i++) await v.advance(1 / 60, { waitGpu: true });
      await waitRaf();
      return { sub, frames, errs: errs.slice(), warns: warns.slice() };
    }
    // GE-143: Thin fibre with msaa: 4, taa: false (smooth coverage, no static IGN dither holes!)
    if (sub === 'ge143Ref' || sub === 'ge143Msaa4') {
      await setupCardScene({ eyeZ: 1.2, cardZ: -0.1, msaa: 4, taa: false });
      if (sub === 'ge143Msaa4') {
        const s = makeSingleVerticalStrand(0, -0.35, 0.35, 0.0, 8, 0.0006);
        await v.addStrands('f143', {
          curvePositions: s.curvePositions, curveRadii: s.curveRadii, curveOffsets: s.curveOffsets,
          color: [0.01, 0.01, 0.01], roughness: 0.6, castShadow: false,
        });
      }
      await v.whenReady();
      for (let i = 0; i < 4; i++) await v.advance(1 / 60, { waitGpu: true });
      await waitRaf();
      return { sub, errs: errs.slice(), warns: warns.slice() };
    }
    return { errs: ['bad wa7 sub'], warns: [] };
  },

  // -------------------------------------------------------------------------
  // WA-8 (GE-101): Live WebGL 2 defineMaterial sampling 2d-array layer 1 + 3d slice 1
  // -------------------------------------------------------------------------
  async wa8() {
    dispose(); resetLogs();
    // 2d-array: 2x2x2 — layer 0 = pure RED, layer 1 = pure GREEN
    const arrData = new Uint8Array(2 * 2 * 2 * 4);
    for (let i = 0; i < 4; i++) arrData.set([255, 0, 0, 255], i * 4);
    for (let i = 4; i < 8; i++) arrData.set([0, 255, 0, 255], i * 4);
    // 3d: 2x2x2 — slice 0 = pure RED, slice 1 = pure BLUE
    const volData = new Uint8Array(2 * 2 * 2 * 4);
    for (let i = 0; i < 4; i++) volData.set([255, 0, 0, 255], i * 4);
    for (let i = 4; i < 8; i++) volData.set([0, 0, 255, 255], i * 4);

    const arrMat = defineMaterial((b) => {
      const s = b.sampleTexture(b.uv, { texture: 'uArr', dimension: '2d-array', layer: 1 });
      return { color: b.vec3(s.x, s.y, s.z), roughness: 0.5 };
    }, {
      id: 'wa8_gl2_arr',
      unlit: true,
      textures: { uArr: { dimension: '2d-array', width: 2, height: 2, depth: 2, rgba: arrData } },
    });
    const volMat = defineMaterial((b) => {
      const s = b.sampleTexture(b.vec3(0.5, 0.5, 0.75), { texture: 'uVol', dimension: '3d' });
      return { color: b.vec3(s.x, s.y, s.z), roughness: 0.5 };
    }, {
      id: 'wa8_gl2_vol',
      unlit: true,
      textures: { uVol: { dimension: '3d', width: 2, height: 2, depth: 2, rgba: volData } },
    });

    const sc = createScene({ preset: 'studio', exposure: 1, vignette: 0, bloomStrength: 0, sunIntensity: 0, ambientIntensity: 0, softboxes: [] });
    sc.add('gl2_arr', makeQuad(1.3, 1.8), arrMat, { pos: [-0.85, 0, 0] });
    sc.add('gl2_vol', makeQuad(1.3, 1.8), volMat, { pos: [0.85, 0, 0] });

    v = await mountViewer(vp, sc, {
      preferredBackend: 'webgl2', strictBackend: true, quality: 'high',
      toneMapping: 'none', msaa: 1, ssao: false, ssgi: false, shadows: false, continuous: false, autoFrame: false,
    });
    v.setAutoRender?.(false);
    v.setCamera({ eye: [0, 0, 3.8], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
    await v.whenReady();
    for (let i = 0; i < 3; i++) await v.advance(1 / 60, { waitGpu: true });
    if (v.renderer?.render) v.renderer.render(v.getCamera(), 0, { force: true });
    await waitRaf();
    const glErr = v.renderer.gl.getError();
    return { backend: v.backend, glErr, errs: errs.slice(), warns: warns.slice() };
  },
};
window.__waReady = true;
</script></body></html>`;

// ---------------------------------------------------------------------------
// Sequential Live RTX 3060 Hardware Runner (`requireHardware: true`)
// ---------------------------------------------------------------------------
const shouldRun = (id) => !ONLY || ONLY.has(id.toUpperCase());
let allPass = true;
const summary = [];

function record(id, pass, detail) {
  if (!pass) allPass = false;
  summary.push({ id, pass: Boolean(pass), detail });
  console.log(`${pass ? 'PASS' : 'FAIL'} [${id}] ${JSON.stringify(detail)}`);
}

const srv = await serve({ pages: { '/__wavea.html': WAVEA_HTML } });
let chrome = null;
try {
  chrome = await openChrome({
    width: WIDTH,
    height: HEIGHT,
    dpr: 1,
    requireHardware: true,
    uncapped: true,
    gpuLock: true,
    lockLabel: 'wave-a-gpu-rtx',
  });
  await chrome.goto(srv.url + '__wavea.html', 'window.__waReady === true', 30000);
  console.log('ADAPTERS:', JSON.stringify(chrome.adapters));

  // WA-1 (GE-108)
  if (shouldRun('WA-1')) {
    const out = {};
    let ok = true;
    const allErrs = [], allWarns = [];
    for (const backend of ['webgpu', 'webgl2']) {
      out[backend] = {};
      for (const tm of ['none', 'pbr-neutral', 'agx']) {
        const r1 = await chrome.evaluate(`window.__wa.wa1('${backend}', '${tm}', 1.0)`);
        const p1 = Buffer.from(await chrome.screenshot(), 'base64');
        const r01 = await chrome.evaluate(`window.__wa.wa1('${backend}', '${tm}', 0.1)`);
        const p01 = Buffer.from(await chrome.screenshot(), 'base64');
        const s1 = regionStats(p1, 260, 140, 380, 220);
        const s01 = regionStats(p01, 260, 140, 380, 220);
        out[backend][tm] = { exp1: s1.luma, exp01: s01.luma, rgb1: [s1.r, s1.g, s1.b], glErr: [r1.glErr, r01.glErr] };
        allErrs.push(...r1.errs, ...r01.errs);
        allWarns.push(...r1.warns, ...r01.warns);
        const [lo, hi] = tm === 'none' ? [114, 122] : tm === 'pbr-neutral' ? [98, 112] : [118, 136];
        if (!(s1.luma >= lo && s1.luma <= hi && Math.abs(s1.luma - s01.luma) <= 1.5 && r1.glErr === 0 && r01.glErr === 0)) ok = false;
      }
    }
    if (allErrs.length || allWarns.length) ok = false;
    record('WA-1', ok, { results: out, errs: allErrs, warns: allWarns });
  }

  // WA-2 (GE-109, GE-153)
  if (shouldRun('WA-2')) {
    const rInit = await chrome.evaluate("window.__wa.wa2('init')");
    const pInit = Buffer.from(await chrome.screenshot(), 'base64');
    const rGreen = await chrome.evaluate("window.__wa.wa2('greenTex')");
    const pGreen = Buffer.from(await chrome.screenshot(), 'base64');
    const rRed = await chrome.evaluate("window.__wa.wa2('redUniform')");
    const pRed = Buffer.from(await chrome.screenshot(), 'base64');
    const rArr = await chrome.evaluate("window.__wa.wa2('matArray')");
    const pArr = Buffer.from(await chrome.screenshot(), 'base64');

    const initL = regionStats(pInit, 200, 130, 290, 230);
    const initR = regionStats(pInit, 350, 130, 440, 230);
    const grnL = regionStats(pGreen, 200, 130, 290, 230);
    const grnR = regionStats(pGreen, 350, 130, 440, 230);
    const redL = regionStats(pRed, 200, 130, 290, 230);
    const redR = regionStats(pRed, 350, 130, 440, 230);
    const arrL = regionStats(pArr, 200, 130, 290, 230);
    const arrR = regionStats(pArr, 350, 130, 440, 230);
    const errs = [...rInit.errs, ...rGreen.errs, ...rRed.errs, ...rArr.errs];
    const warns = [...rInit.warns, ...rGreen.warns, ...rRed.warns, ...rArr.warns];
    const pass = Boolean(
      rGreen.ok && rRed.ok
      && initL.r > 235 && initL.g > 235 && initL.b > 235 && initR.r > 235 && initR.g > 235 && initR.b > 235
      && grnL.g > 235 && grnL.r < 15 && grnL.b < 15 && grnR.g > 235 && grnR.r < 15 && grnR.b < 15
      && redL.r > 235 && redL.g < 15 && redL.b < 15 && redR.r > 235 && redR.g < 15 && redR.b < 15
      && arrL.r > 235 && arrL.b < 15 && arrR.b > 235 && arrR.r < 15
      && errs.length === 0 && warns.length === 0,
    );
    record('WA-2', pass, {
      init: { L: [initL.r, initL.g, initL.b], R: [initR.r, initR.g, initR.b] },
      greenTex: { ok: rGreen.ok, L: [grnL.r, grnL.g, grnL.b], R: [grnR.r, grnR.g, grnR.b] },
      redUniform: { ok: rRed.ok, L: [redL.r, redL.g, redL.b], R: [redR.r, redR.g, redR.b] },
      matArray: { L: [arrL.r, arrL.g, arrL.b], R: [arrR.r, arrR.g, arrR.b] },
      errs, warns,
    });
  }

  // WA-3 (GE-135)
  if (shouldRun('WA-3')) {
    const res = {};
    let ok = true;
    const errs = [], warns = [];
    for (const mode of ['additive', 'premultiplied', 'noDepth']) {
      const r = await chrome.evaluate(`window.__wa.wa3('${mode}')`);
      const p = Buffer.from(await chrome.screenshot(), 'base64');
      const left = regionStats(p, 195, 130, 235, 230);
      const right = regionStats(p, 405, 130, 445, 230);
      res[mode] = { leftRgb: [left.r, left.g, left.b], rightRgb: [right.r, right.g, right.b] };
      errs.push(...r.errs); warns.push(...r.warns);
      if (!(left.b > left.r + 60 && right.r > right.b + 60)) ok = false;
    }
    if (errs.length || warns.length) ok = false;
    record('WA-3', ok, { modes: res, errs, warns });
  }

  // WA-4 (GE-026, GE-054)
  if (shouldRun('WA-4')) {
    const res = {};
    let ok = true;
    const errs = [], warns = [];
    for (const order of ['matFirst', 'domFirst']) {
      const r = await chrome.evaluate(`window.__wa.wa4('${order}')`);
      const p = Buffer.from(await chrome.screenshot(), 'base64');
      // Quad centered at x = -0.3 -> screen x ≈ 290
      const st = regionStats(p, 240, 130, 340, 230);
      res[order] = { rgb: [st.r, st.g, st.b], maxSampled: r.maxSampled };
      errs.push(...r.errs); warns.push(...r.warns);
      // Unlit sRGB of (215/255, 155/255, 95/255) = (0.843, 0.608, 0.373) -> linToSrgb ≈ (236, 205, 165)
      // Strict non-magenta/non-black check proving ALL 4 textures sampled validly!
      if (!(st.r > 210 && st.g > 175 && st.g < 230 && st.b > 135 && st.b < 195 && st.r > st.g + 15 && st.g > st.b + 15)) ok = false;
    }
    if (errs.length || warns.length) ok = false;
    record('WA-4', ok, { orders: res, errs, warns });
  }

  // WA-5 (GE-117)
  if (shouldRun('WA-5')) {
    const rNo = await chrome.evaluate('window.__wa.wa5(false)');
    const pNo = Buffer.from(await chrome.screenshot(), 'base64');
    const rOcc = await chrome.evaluate('window.__wa.wa5(true)');
    const pOcc = Buffer.from(await chrome.screenshot(), 'base64');
    // Scan horizontal strip y=[150..210], x=[240..440] to locate the darkest shadow column cast by the 2 cm occluder (outside the occluder itself!)
    const a = decodePngRgba(pNo);
    const b = decodePngRgba(pOcc);
    let bestDrop = 0, bestX = -1, bestNoL = 0, bestOccL = 0;
    // Also measure fixed lit reference column far left (x=180..220)
    const litRef = regionStats(pOcc, 170, 150, 210, 210);
    // Find where occluder shadow falls (receiver pixels strictly darkened vs pNo, NOT the dark occluder box itself!)
    // Since occluder is at x=+0.24..+0.35 (back z=0.02..front z=0.10), check shadow strip strictly left of occluder (x ≈ 0.03..0.12)
    // Wait: let's inspect the exact shadow band by finding the contiguous shadow columns left of the occluder's left edge!
    const colProfile = [];
    for (let x = 260; x <= 420; x += 2) {
      let sNo = 0, sOcc = 0, n = 0;
      for (let y = 155; y < 205; y++) {
        const i = (y * a.width + x) * 4;
        sNo += 0.2126 * a.rgba[i] + 0.7152 * a.rgba[i + 1] + 0.0722 * a.rgba[i + 2];
        sOcc += 0.2126 * b.rgba[i] + 0.7152 * b.rgba[i + 1] + 0.0722 * b.rgba[i + 2];
        n++;
      }
      const lNo = sNo / n, lOcc = sOcc / n;
      colProfile.push({ x, lNo: +lNo.toFixed(1), lOcc: +lOcc.toFixed(1) });
    }
    // Occluder box itself sits at x_world ∈ [0.13, 0.35], front z=0.10. From eye=[-0.35,0,1.45] looking at [0.05,0,0]:
    // Left edge of occluder (0.13, 0, 0.02..0.10) projects around screen x ≈ 355..365; shadow extends to x_world ≈ 0.03 (screen x ≈ 315..350)!
    const shadowBand = regionStats(pOcc, 318, 155, 344, 205);
    const noOccBand = regionStats(pNo, 318, 155, 344, 205);
    for (const c of colProfile) {
      if (c.x >= 305 && c.x <= 348 && (c.lNo - c.lOcc) > bestDrop) {
        bestDrop = c.lNo - c.lOcc; bestX = c.x; bestNoL = c.lNo; bestOccL = c.lOcc;
      }
    }
    const errs = [...rNo.errs, ...rOcc.errs];
    const warns = [...rNo.warns, ...rOcc.warns];
    const pass = Boolean(
      noOccBand.luma > 80 && litRef.luma > 80
      && bestDrop > 45 && bestOccL < bestNoL * 0.55
      && errs.length === 0 && warns.length === 0,
    );
    record('WA-5', pass, {
      litRefLuma: litRef.luma,
      shadowBandNoOcc: noOccBand.luma,
      shadowBandWithOcc: shadowBand.luma,
      bestShadowCol: { x: bestX, noOcc: bestNoL, withOcc: bestOccL, drop: +bestDrop.toFixed(1) },
      errs, warns,
    });
  }

  // WA-6 (GE-100, GE-110, GE-048)
  if (shouldRun('WA-6')) {
    const rOpen = await chrome.evaluate("window.__wa.wa6('thinOpen')");
    const pOpen = Buffer.from(await chrome.screenshot(), 'base64');
    const rBlk = await chrome.evaluate("window.__wa.wa6('thinBlocked')");
    const pBlk = Buffer.from(await chrome.screenshot(), 'base64');
    const rSpot = await chrome.evaluate("window.__wa.wa6('spotThinVsThick')");
    const pSpot = Buffer.from(await chrome.screenshot(), 'base64');
    const rThickOff = await chrome.evaluate("window.__wa.wa6('thickBackPointOff')");
    const pThickOff = Buffer.from(await chrome.screenshot(), 'base64');
    const rThick = await chrome.evaluate("window.__wa.wa6('thickBackPoint')");
    const pThick = Buffer.from(await chrome.screenshot(), 'base64');
    const rRdgOff = await chrome.evaluate("window.__wa.wa6('ridgeOff')");
    const pRdgOff = Buffer.from(await chrome.screenshot(), 'base64');
    const rRdgOn = await chrome.evaluate("window.__wa.wa6('ridgeOn')");
    const pRdgOn = Buffer.from(await chrome.screenshot(), 'base64');

    const stOpen = regionStats(pOpen, 260, 130, 380, 230);
    const stBlk = regionStats(pBlk, 260, 130, 380, 230);
    const stSpotThin = regionStats(pSpot, 195, 130, 275, 230);
    const stSpotThick = regionStats(pSpot, 365, 130, 445, 230);
    const stThickOff = regionStats(pThickOff, 270, 130, 370, 230);
    const stThickSph = regionStats(pThick, 270, 130, 370, 230);
    const ridgeLit = regionStats(pRdgOn, 210, 120, 300, 240);
    const ridgeCrease = ridgeCreaseStats(pRdgOff, pRdgOn, 323, 355, 110, 250);

    const errs = [...rOpen.errs, ...rBlk.errs, ...rSpot.errs, ...rThickOff.errs, ...rThick.errs, ...rRdgOff.errs, ...rRdgOn.errs];
    const warns = [...rOpen.warns, ...rBlk.warns, ...rSpot.warns, ...rThickOff.warns, ...rThick.warns, ...rRdgOff.warns, ...rRdgOn.warns];
    const ge100Ok = stOpen.luma > 18 && stOpen.r > stOpen.b + 10 && stBlk.luma < stOpen.luma * 0.45 && stSpotThin.luma > stSpotThick.luma + 15;
    const ge110Ok = Math.abs(stThickSph.luma - stThickOff.luma) <= 1.5 && stThickSph.luma < 22;
    const ge048Ok = ridgeLit.luma > 110 && ridgeCrease.maxRedDiff < 10;
    record('WA-6', ge100Ok && ge110Ok && ge048Ok && errs.length === 0 && warns.length === 0, {
      ge100: { open: [stOpen.r, stOpen.g, stOpen.b, stOpen.luma], blocked: [stBlk.r, stBlk.g, stBlk.b, stBlk.luma], spotThinLuma: stSpotThin.luma, spotThickLuma: stSpotThick.luma },
      ge110: { backLightOffLuma: stThickOff.luma, backLightOnLuma: stThickSph.luma, delta: +(stThickSph.luma - stThickOff.luma).toFixed(2) },
      ge048: { ridgeLitLuma: ridgeLit.luma, ridgeCrease },
      errs, warns,
    });
  }

  // WA-7 (GE-129, GE-141, GE-142, GE-130, GE-143)
  if (shouldRun('WA-7')) {
    const rRefFlat = await chrome.evaluate("window.__wa.wa7('refFlat')");
    const pRefFlat = Buffer.from(await chrome.screenshot(), 'base64');

    // GE-129
    const r129Ref = await chrome.evaluate("window.__wa.wa7('ge129Ref')");
    const p129Ref = Buffer.from(await chrome.screenshot(), 'base64');
    const r129Bef = await chrome.evaluate("window.__wa.wa7('ge129Before')");
    const p129Bef = Buffer.from(await chrome.screenshot(), 'base64');
    const r129Aft = await chrome.evaluate("window.__wa.wa7('ge129After')");
    const p129Aft = Buffer.from(await chrome.screenshot(), 'base64');
    const d129Bef = darkeningStats(p129Ref, p129Bef, 300, 100, 350, 260);
    const d129Aft = darkeningStats(p129Ref, p129Aft, 300, 100, 350, 260);
    const ratio129 = +(d129Aft.sumDark / Math.max(1, d129Bef.sumDark)).toFixed(3);

    // GE-141
    const r141One = await chrome.evaluate("window.__wa.wa7('ge141One')");
    const p141One = Buffer.from(await chrome.screenshot(), 'base64');
    const r141Six = await chrome.evaluate("window.__wa.wa7('ge141Six')");
    const p141Six = Buffer.from(await chrome.screenshot(), 'base64');
    const d141One = darkeningStats(pRefFlat, p141One, 305, 80, 335, 280);
    const d141Six = darkeningStats(pRefFlat, p141Six, 305, 80, 335, 280);
    const ratio141 = +(d141Six.sumDark / Math.max(1, d141One.sumDark)).toFixed(3);

    // GE-142
    const r142Ref = await chrome.evaluate("window.__wa.wa7('ge142Ref')");
    const p142Ref = Buffer.from(await chrome.screenshot(), 'base64');
    const r142_3 = await chrome.evaluate("window.__wa.wa7('ge142_3mm')");
    const p142_3 = Buffer.from(await chrome.screenshot(), 'base64');
    const r142_05 = await chrome.evaluate("window.__wa.wa7('ge142_05mm')");
    const p142_05 = Buffer.from(await chrome.screenshot(), 'base64');
    const d142_3 = darkeningStats(p142Ref, p142_3, 305, 80, 335, 280);
    const d142_05 = darkeningStats(p142Ref, p142_05, 305, 80, 335, 280);
    const ratio142 = +(d142_05.sumDark / Math.max(1, d142_3.sumDark)).toFixed(3);

    // GE-130
    const r130No = await chrome.evaluate("window.__wa.wa7('ge130NoTaa')");
    const p130No = Buffer.from(await chrome.screenshot(), 'base64');
    const r130Taa = await chrome.evaluate("window.__wa.wa7('ge130Taa48')");
    const p130Taa = Buffer.from(await chrome.screenshot(), 'base64');
    const d130No = darkeningStats(pRefFlat, p130No, 305, 80, 335, 280);
    const d130Taa = darkeningStats(pRefFlat, p130Taa, 305, 80, 335, 280);
    const ratio130 = +(d130Taa.sumDark / Math.max(1, d130No.sumDark)).toFixed(3);

    // GE-143
    const r143Ref = await chrome.evaluate("window.__wa.wa7('ge143Ref')");
    const p143Ref = Buffer.from(await chrome.screenshot(), 'base64');
    const r143Ms4 = await chrome.evaluate("window.__wa.wa7('ge143Msaa4')");
    const p143Ms4 = Buffer.from(await chrome.screenshot(), 'base64');
    const d143Ms4 = darkeningStats(p143Ref, p143Ms4, 305, 80, 335, 280);

    const allR = [rRefFlat, r129Ref, r129Bef, r129Aft, r141One, r141Six, r142Ref, r142_3, r142_05, r130No, r130Taa, r143Ref, r143Ms4];
    const errs = allR.flatMap((x) => x.errs);
    const warns = allR.flatMap((x) => x.warns);

    const ok129 = d129Bef.sumDark > 50 && ratio129 >= 0.5 && ratio129 <= 1.8;
    const ok141 = d141One.sumDark > 100 && ratio141 >= 3.0;
    const ok142 = d142_3.sumDark > 100 && ratio142 >= 0.80;
    const ok130 = d130No.sumDark > 100 && ratio130 >= 0.75;
    const ok143 = d143Ms4.sumDark > 200 && d143Ms4.zeroRows === 0 && d143Ms4.maxDark < 140 && d143Ms4.rowCv < 0.45;
    record('WA-7', ok129 && ok141 && ok142 && ok130 && ok143 && errs.length === 0 && warns.length === 0, {
      ge129: { bef: d129Bef.sumDark, aft: d129Aft.sumDark, ratio: ratio129, ok: ok129 },
      ge141: { one: d141One.sumDark, six: d141Six.sumDark, ratio: ratio141, ok: ok141 },
      ge142: { d3mm: d142_3.sumDark, d05mm: d142_05.sumDark, ratio: ratio142, ok: ok142 },
      ge130: { noTaa: d130No.sumDark, taa48: d130Taa.sumDark, ratio: ratio130, ok: ok130 },
      ge143: { msaa4: d143Ms4, ok: ok143 },
      errs, warns,
    });
  }

  // WA-8 (GE-101)
  if (shouldRun('WA-8')) {
    const r = await chrome.evaluate('window.__wa.wa8()');
    const p = Buffer.from(await chrome.screenshot(), 'base64');
    const leftArr = regionStats(p, 195, 120, 265, 240);
    const rightVol = regionStats(p, 375, 120, 445, 240);
    const pass = Boolean(
      r.backend === 'webgl2' && r.glErr === 0
      && leftArr.g > 235 && leftArr.r < 15 && leftArr.b < 15
      && rightVol.b > 235 && rightVol.r < 15 && rightVol.g < 15
      && r.errs.length === 0 && r.warns.length === 0,
    );
    record('WA-8', pass, {
      backend: r.backend,
      glErr: r.glErr,
      arrLayer1Rgb: [leftArr.r, leftArr.g, leftArr.b],
      volSlice1Rgb: [rightVol.r, rightVol.g, rightVol.b],
      errs: r.errs, warns: r.warns,
    });
  }

  const cdpLogs = chrome.logs.slice();
  record('CDP-LOGS', cdpLogs.length === 0, { logs: cdpLogs });
} finally {
  if (chrome) await chrome.close();
  await srv.close();
}

console.log(`WAVE_A_RTX_ALL_PASS=${allPass} (${summary.filter((s) => s.pass).length}/${summary.length})`);
if (!allPass) process.exit(1);
