#!/usr/bin/env node
// PR 0.5 + Zero-Workaround Live RTX 3060 Hardware Verification Runner (Gates T5-1 through T5-7)
// Runs real headless Chrome (WebGPU + WebGL 2 + Software) sequentially under the cross-process GPU mutex (`scripts/chrome.mjs`).
// Proves every PR 0.5 & zero-workaround contract via real GPU readbacks, screenshots, and pixel/pick/pass proofs (0 errors):
//   T5-1: `addStrands` coverage/width scaling 1 m -> 2 m, root follows rotated head joint, `setStrandBuffers` compute-updated
//         curves with 0 CPU uploads, and per-strand `rt.mv` velocity nonzero moving / 0 at rest
//   T5-2: 90°-side-lit hair lock casts 4-layer DOM transmittance shadow onto BOTH standard PBR plane AND `defineMaterial`
//         skin cheek — halving density raises transmittance, AND ambient/IBL fill light on shadowed cheek stays un-darkened
//   T5-3: Skinned & `defineMaterial` `wboit` + `softTips` strands render with 0 validation errors & reversed draw-order invariance
//   T5-4: `defineMaterial` `normal` output visibly tilts specular on WebGPU, WebGL 2, and Software (0 compile errors);
//         per-pixel SSSS `sss` (0.0 vs 1.0) blurs high-radius zone while keeping zero-radius zone sharp
//   T5-5: Unified single-slab `MeshData.groups` returns distinct per-group IDs via `pickAt` on WebGPU, WebGL 2, and Software
//   T5-6: `viewer.setPreSkin(true)` + `viewer.setTAAU(true)` + `viewer.resetHistory('hero')` zeroes velocity spike across a teleport
//   T5-7: Held-pose skinned mesh caches sun shadow (0 unnecessary shadow draws on steady frames) AND updates immediately on
//         pose change or `ctx.invalidateShadows()`
//
// Usage:
//   node test/pr05-gpu-rtx.mjs                 run all 7 gates on live GPU
//   node test/pr05-gpu-rtx.mjs --only T5-1,T5-4  run a subset of gates
//   node test/pr05-gpu-rtx.mjs --cpu           run on SwiftShader software WebGPU

import { inflateSync } from 'node:zlib';
import { flag, openChrome, option, serve } from '../scripts/chrome.mjs';

const CPU = flag('--cpu');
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
  if (!(width > 0 && height > 0) || bitDepth !== 8) {
    throw new Error(`Unsupported PNG: ${width}x${height} bitDepth=${bitDepth}`);
  }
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

function diffRegion(bufA, bufB, x0, y0, x1, y1, thr = 6) {
  const a = decodePngRgba(bufA);
  const b = decodePngRgba(bufB);
  const rx0 = Math.max(0, x0), ry0 = Math.max(0, y0);
  const rx1 = Math.min(a.width, x1), ry1 = Math.min(a.height, y1);
  let changed = 0, maxCh = 0, sumAbs = 0, n = 0;
  for (let y = ry0; y < ry1; y++) {
    for (let x = rx0; x < rx1; x++) {
      const i = (y * a.width + x) * 4;
      const dr = Math.abs(a.rgba[i] - b.rgba[i]);
      const dg = Math.abs(a.rgba[i + 1] - b.rgba[i + 1]);
      const db = Math.abs(a.rgba[i + 2] - b.rgba[i + 2]);
      const mx = Math.max(dr, dg, db);
      if (mx > maxCh) maxCh = mx;
      if (mx >= thr) changed++;
      sumAbs += (dr + dg + db) / 3;
      n++;
    }
  }
  return { changed, maxCh, meanAbs: +(sumAbs / Math.max(1, n)).toFixed(2) };
}

function regionStats(buf, x0, y0, x1, y1, litThr = 18) {
  const a = decodePngRgba(buf);
  const rx0 = Math.max(0, x0), ry0 = Math.max(0, y0);
  const rx1 = Math.min(a.width, x1), ry1 = Math.min(a.height, y1);
  let r = 0, g = 0, b = 0, sumLuma = 0, maxLuma = 0, minLuma = 255, lit = 0, n = 0;
  for (let y = ry0; y < ry1; y++) {
    for (let x = rx0; x < rx1; x++) {
      const i = (y * a.width + x) * 4;
      const cr = a.rgba[i], cg = a.rgba[i + 1], cb = a.rgba[i + 2];
      const l = 0.2126 * cr + 0.7152 * cg + 0.0722 * cb;
      r += cr; g += cg; b += cb; sumLuma += l;
      if (l > maxLuma) maxLuma = l;
      if (l < minLuma) minLuma = l;
      if (l >= litThr) lit++;
      n++;
    }
  }
  const inv = 1 / Math.max(1, n);
  return {
    r: +(r * inv).toFixed(1),
    g: +(g * inv).toFixed(1),
    b: +(b * inv).toFixed(1),
    luma: +(sumLuma * inv).toFixed(2),
    sumLuma: +sumLuma.toFixed(1),
    minLuma: +minLuma.toFixed(1),
    maxLuma: +maxLuma.toFixed(1),
    lit,
    n,
  };
}

// ---------------------------------------------------------------------------
// Browser Harness HTML (WebGPU + WebGL 2 + Software served against /src/*)
// ---------------------------------------------------------------------------
const PR05_HTML = `<!doctype html>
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
  if (!dev || dev.__pr05h) return;
  dev.__pr05h = true;
  dev.addEventListener('uncapturederror', (e) => errs.push('uncaptured: ' + (e?.error?.message || e?.error)));
}

function dispose() {
  if (v) { try { v.dispose(); } catch { /* viewer already disposed */ } v = null; }
  vp.innerHTML = '';
}
function resetLogs() { errs.length = 0; warns.length = 0; }
const waitRaf = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));

// --- GPU Motion Vector Readback Helper (strictly WebGPU 1.0 legal) ---
const MV_READ_WGSL = \`
struct Rect { x0: u32, y0: u32, w: u32, h: u32 };
@group(0) @binding(0) var<uniform> u_rect: Rect;
@group(0) @binding(1) var mvTex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> outMv: array<vec2f>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u_rect.w || gid.y >= u_rect.h) { return; }
  let c = vec2i(i32(u_rect.x0 + gid.x), i32(u_rect.y0 + gid.y));
  let mv = textureLoad(mvTex, c, 0).xy;
  outMv[gid.y * u_rect.w + gid.x] = mv;
}
\`;

const mvPipeCache = new WeakMap();
function getMvReadPipe(device) {
  let st = mvPipeCache.get(device);
  if (st) return st;
  const C = GPUShaderStage.COMPUTE;
  const bgl = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: C, buffer: { type: 'uniform' } },
      { binding: 1, visibility: C, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } },
      { binding: 2, visibility: C, buffer: { type: 'storage' } },
    ],
  });
  const pipe = device.createComputePipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
    compute: { module: device.createShaderModule({ code: MV_READ_WGSL }), entryPoint: 'main' },
  });
  st = { bgl, pipe };
  mvPipeCache.set(device, st);
  return st;
}

async function readMvRegion(vw, x0, y0, x1, y1) {
  const r = vw.renderer;
  const dev = r.device;
  const targets = r.getFrameGraphTargets?.();
  const mvView = targets?.motionView ?? r._rt?.mvv ?? null;
  if (!mvView) return { missing: true, count: 0, nonzero: 0, avgVx: 0, avgVy: 0, avgAbsVx: 0, avgAbsVy: 0, avgMag: 0, maxMag: 0 };
  const w = Math.max(1, x1 - x0), h = Math.max(1, y1 - y0);
  const byteLen = w * h * 8;
  const { bgl, pipe } = getMvReadPipe(dev);
  const uni = dev.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  dev.queue.writeBuffer(uni, 0, new Uint32Array([x0, y0, w, h]));
  const dst = dev.createBuffer({ size: byteLen, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const stage = dev.createBuffer({ size: byteLen, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const bg = dev.createBindGroup({
    layout: bgl,
    entries: [
      { binding: 0, resource: { buffer: uni } },
      { binding: 1, resource: mvView },
      { binding: 2, resource: { buffer: dst } },
    ],
  });
  const enc = dev.createCommandEncoder();
  const cp = enc.beginComputePass();
  cp.setPipeline(pipe);
  cp.setBindGroup(0, bg);
  cp.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8), 1);
  cp.end();
  enc.copyBufferToBuffer(dst, 0, stage, 0, byteLen);
  dev.queue.submit([enc.finish()]);
  await stage.mapAsync(GPUMapMode.READ);
  const f = new Float32Array(stage.getMappedRange(0, byteLen).slice(0));
  stage.unmap();
  uni.destroy(); dst.destroy(); stage.destroy();
  let sx = 0, sy = 0, sax = 0, say = 0, sm = 0, mm = 0, nz = 0;
  const n = w * h;
  for (let i = 0; i < n; i++) {
    const vx = f[i * 2], vy = f[i * 2 + 1];
    const mag = Math.hypot(vx, vy);
    sx += vx; sy += vy; sax += Math.abs(vx); say += Math.abs(vy); sm += mag;
    if (mag > mm) mm = mag;
    if (mag > 1e-4) nz++;
  }
  return {
    missing: false, count: n, nonzero: nz,
    avgVx: +(sx / n).toFixed(6), avgVy: +(sy / n).toFixed(6),
    avgAbsVx: +(sax / n).toFixed(6), avgAbsVy: +(say / n).toFixed(6),
    avgMag: +(sm / n).toFixed(6), maxMag: +mm.toFixed(6),
  };
}

// --- Geometry, Matrix & Strand Builders ---
function makeQuad(w = 2, h = 2, opts = {}) {
  const hw = w / 2, hh = h / 2;
  const cx = opts.cx ?? 0, cy = opts.cy ?? 0, cz = opts.cz ?? 0;
  return {
    positions: new Float32Array([cx - hw, cy - hh, cz, cx + hw, cy - hh, cz, cx + hw, cy + hh, cz, cx - hw, cy + hh, cz]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]),
    uvs: new Float32Array([0, 1, 1, 1, 1, 0, 0, 0]),
    uvs1: new Float32Array([0, 1, 1, 1, 1, 0, 0, 0]),
    tangents: new Float32Array([1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1]),
    indices: new Uint16Array([0, 1, 2, 0, 2, 3]),
  };
}

function makeSkinnedQuad(w = 2, h = 2, opts = {}) {
  const q = makeQuad(w, h, opts);
  q.joints = new Uint16Array(16);
  q.weights = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);
  return q;
}

function makeIdentityMat4(tx = 0, ty = 0, tz = 0) {
  return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, tx, ty, tz, 1]);
}

function makeRotZMat4(rad, tx = 0, ty = 0, tz = 0) {
  const c = Math.cos(rad), s = Math.sin(rad);
  return new Float32Array([c, s, 0, 0, -s, c, 0, 0, 0, 0, 1, 0, tx, ty, tz, 1]);
}

function makeVerticalCurtainStrands(count, ptsPerStrand, x0, x1, y0, y1, z0, z1, radius) {
  const totalPts = count * ptsPerStrand;
  const curvePositions = new Float32Array(totalPts * 3);
  const curveRadii = new Float32Array(totalPts);
  const curveOffsets = new Uint32Array(count + 1);
  let p = 0;
  for (let s = 0; s < count; s++) {
    curveOffsets[s] = p;
    const u = count > 1 ? s / (count - 1) : 0.5;
    const x = x0 + (x1 - x0) * u;
    const z = z0 + (z1 - z0) * ((s % 5) / 4);
    for (let k = 0; k < ptsPerStrand; k++) {
      const t = k / (ptsPerStrand - 1);
      curvePositions[p * 3] = x;
      curvePositions[p * 3 + 1] = y1 - (y1 - y0) * t;
      curvePositions[p * 3 + 2] = z;
      curveRadii[p] = radius * (1.0 - 0.15 * t);
      p++;
    }
  }
  curveOffsets[count] = p;
  return { curvePositions, curveRadii, curveOffsets, totalPts };
}

function makeHorizontalTuftStrands(count, ptsPerStrand, xStart, xEnd, y0, y1, radius) {
  const totalPts = count * ptsPerStrand;
  const curvePositions = new Float32Array(totalPts * 3);
  const curveRadii = new Float32Array(totalPts);
  const curveOffsets = new Uint32Array(count + 1);
  let p = 0;
  for (let s = 0; s < count; s++) {
    curveOffsets[s] = p;
    const u = count > 1 ? s / (count - 1) : 0.5;
    const y = y0 + (y1 - y0) * u;
    for (let k = 0; k < ptsPerStrand; k++) {
      const t = k / (ptsPerStrand - 1);
      curvePositions[p * 3] = xStart + (xEnd - xStart) * t;
      curvePositions[p * 3 + 1] = y;
      curvePositions[p * 3 + 2] = 0;
      curveRadii[p] = radius * (1.0 - 0.1 * t);
      p++;
    }
  }
  curveOffsets[count] = p;
  return { curvePositions, curveRadii, curveOffsets, totalPts };
}

window.__pr05 = {
  // -------------------------------------------------------------------------
  // T5-1: addStrands coverage/width scaling 1m->2m, root follows rotated head joint,
  //       setStrandBuffers compute-updated curves (0 CPU uploads), per-strand rt.mv
  // -------------------------------------------------------------------------
  async t51(stage) {
    if (stage === 'scale1m') {
      dispose(); resetLogs();
      const sc = createScene({
        preset: 'studio', sunElevation: 32, sunAzimuth: 18, sunIntensity: 3.6,
        ambientIntensity: 0.45, bloomStrength: 0, shadowStrength: 0, softboxes: [],
      });
      sc.add('bg', makeQuad(14, 10), sc.addMaterial({ color: [0, 0, 0], unlit: true }), { pos: [0, 0, -2.5], castShadow: false, receiveShadow: false });
      v = await mountViewer(vp, sc, {
        preferredBackend: 'webgpu', strictBackend: true, quality: 'high',
        msaa: 1, ssao: false, ssgi: false, shadows: false, continuous: false, autoFrame: false,
      });
      hook(v);
      const hair = makeVerticalCurtainStrands(24, 8, -0.26, 0.26, -0.32, 0.32, 0, 0, 0.0022);
      await v.addStrands('hair_scale', {
        curvePositions: hair.curvePositions,
        curveRadii: hair.curveRadii,
        curveOffsets: hair.curveOffsets,
        color: [0.95, 0.84, 0.62],
        roughness: 0.32,
        castShadow: false,
      });
      v.setCamera({ eye: [0, 0, 1.0], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
      await v.whenReady();
      for (let i = 0; i < 4; i++) await v.advance(1 / 60, { waitGpu: true });
      await waitRaf();
      return { errs: errs.slice(), warns: warns.slice() };
    }
    if (stage === 'scale2m') {
      resetLogs();
      v.setCamera({ eye: [0, 0, 2.0], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
      for (let i = 0; i < 4; i++) await v.advance(1 / 60, { waitGpu: true });
      await waitRaf();
      return { errs: errs.slice(), warns: warns.slice() };
    }
    if (stage === 'root0') {
      dispose(); resetLogs();
      const sc = createScene({
        preset: 'studio', sunElevation: 30, sunAzimuth: 15, sunIntensity: 3.5,
        ambientIntensity: 0.45, bloomStrength: 0, shadowStrength: 0, softboxes: [],
      });
      sc.add('bg', makeQuad(14, 10), sc.addMaterial({ color: [0, 0, 0], unlit: true }), { pos: [0, 0, -2.5], castShadow: false, receiveShadow: false });
      const headMesh = geom.sphere(0.18, 16, 12);
      const vc = Math.floor(headMesh.positions.length / 3);
      headMesh.joints = new Uint16Array(vc * 4);
      headMesh.weights = new Float32Array(vc * 4);
      for (let i = 0; i < vc; i++) { headMesh.joints[i * 4] = 1; headMesh.weights[i * 4] = 1; }
      const head = sc.add('head_rig', headMesh, sc.addMaterial({ color: [0.08, 0.08, 0.1], roughness: 0.9 }), { pos: [0, 0, 0] });
      head.skinIndex = 0;
      const jm = new Float32Array(32);
      jm.set(makeIdentityMat4(), 0);
      jm.set(makeIdentityMat4(), 16);
      sc.skins = [{ name: 'head_sk', jointCount: 2, jointMatrices: jm }];

      v = await mountViewer(vp, sc, {
        preferredBackend: 'webgpu', strictBackend: true, quality: 'high',
        msaa: 1, ssao: false, ssgi: false, shadows: false, continuous: false, autoFrame: false,
      });
      hook(v);
      v.setAutoRender?.(false);
      await v.setPreSkin(true);
      v.renderer.requestMotionVectors(true);
      const tuft = makeHorizontalTuftStrands(20, 8, 0.20, 1.05, -0.28, 0.28, 0.012);
      await v.addStrands('hair_root', {
        curvePositions: tuft.curvePositions,
        curveRadii: tuft.curveRadii,
        curveOffsets: tuft.curveOffsets,
        rootSkinId: 'head_rig',
        rootJointIndex: 1,
        color: [0.95, 0.85, 0.58],
        roughness: 0.35,
        castShadow: false,
      });
      v.setCamera({ eye: [0, 0, 3.6], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
      await v.whenReady();
      for (let i = 0; i < 4; i++) await v.advance(1 / 60, { waitGpu: true });
      await waitRaf();
      const mvRest = await readMvRegion(v, 360, 125, 480, 235);
      return { mvRest, errs: errs.slice(), warns: warns.slice() };
    }
    if (stage === 'rootRot') {
      resetLogs();
      // Step 1: small rotation for clean per-strand rt.mv measurement
      const jmStep = new Float32Array(32);
      jmStep.set(makeIdentityMat4(), 0);
      jmStep.set(makeRotZMat4(0.28), 16);
      v.updateSkinMatrices(0, jmStep);
      await v.advance(1 / 60, { waitGpu: true });
      const mvMove = await readMvRegion(v, 355, 85, 475, 200);
      // Hold pose -> rt.mv returns to 0
      await v.advance(1 / 60, { waitGpu: true });
      const mvStill = await readMvRegion(v, 355, 85, 475, 200);

      // Step 2: full 180° Z rotation -> tuft moves completely to the LEFT side
      const jm180 = new Float32Array(32);
      jm180.set(makeIdentityMat4(), 0);
      jm180.set(makeRotZMat4(Math.PI), 16);
      v.updateSkinMatrices(0, jm180);
      for (let i = 0; i < 3; i++) await v.advance(1 / 60, { waitGpu: true });
      await waitRaf();
      return { mvMove, mvStill, errs: errs.slice(), warns: warns.slice() };
    }
    // stage === 'gpuBufA' / 'gpuBufB' (setStrandBuffers compute-updated curves, 0 CPU uploads)
    if (stage === 'gpuBufA') {
      dispose(); resetLogs();
      const sc = createScene({
        preset: 'studio', sunElevation: 30, sunAzimuth: 15, sunIntensity: 3.5,
        ambientIntensity: 0.45, bloomStrength: 0, shadowStrength: 0, softboxes: [],
      });
      sc.add('bg', makeQuad(14, 10), sc.addMaterial({ color: [0, 0, 0], unlit: true }), { pos: [0, 0, -2.5], castShadow: false, receiveShadow: false });
      v = await mountViewer(vp, sc, {
        preferredBackend: 'webgpu', strictBackend: true, quality: 'high',
        msaa: 1, ssao: false, ssgi: false, shadows: false, continuous: false, autoFrame: false,
      });
      hook(v);
      v.setAutoRender?.(false);
      v.renderer.requestMotionVectors(true);
      const hair = makeVerticalCurtainStrands(18, 8, -0.85, -0.35, -0.45, 0.45, 0, 0, 0.012);
      await v.addStrands('hair_gpu', {
        curvePositions: hair.curvePositions,
        curveRadii: hair.curveRadii,
        curveOffsets: hair.curveOffsets,
        color: [0.95, 0.84, 0.55],
        roughness: 0.32,
        castShadow: false,
      });
      const dev = v.renderer.device;
      // Pack vec4f(x, y, z, radius) per CV for storage buffers (aligned in step 2 with actual src/gpu/strands.mjs layout!)
      const packed = new Float32Array(hair.totalPts * 4);
      for (let i = 0; i < hair.totalPts; i++) {
        packed[i * 4] = hair.curvePositions[i * 3];
        packed[i * 4 + 1] = hair.curvePositions[i * 3 + 1];
        packed[i * 4 + 2] = hair.curvePositions[i * 3 + 2];
        packed[i * 4 + 3] = hair.curveRadii[i];
      }
      const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
      const curBuf = dev.createBuffer({ label: 't51-cur-buf', size: packed.byteLength, usage });
      const prevBuf = dev.createBuffer({ label: 't51-prev-buf', size: packed.byteLength, usage });
      dev.queue.writeBuffer(curBuf, 0, packed);
      dev.queue.writeBuffer(prevBuf, 0, packed);
      v.setStrandBuffers('hair_gpu', curBuf, prevBuf);

      const SHIFT_STRAND_WGSL = \`
struct U { count: u32, dx: f32, pad0: u32, pad1: u32 };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read_write> curP: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> prevP: array<vec4f>;
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= u.count) { return; }
  let c = curP[i];
  prevP[i] = c;
  curP[i] = vec4f(c.x + u.dx, c.y, c.z, c.w);
}
\`;
      const bgl = dev.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        ],
      });
      const pipe = dev.createComputePipeline({
        layout: dev.createPipelineLayout({ bindGroupLayouts: [bgl] }),
        compute: { module: dev.createShaderModule({ code: SHIFT_STRAND_WGSL }), entryPoint: 'main' },
      });
      const uniZero = dev.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const uniMove = dev.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const ab0 = new ArrayBuffer(16); new Uint32Array(ab0, 0, 1)[0] = hair.totalPts; new Float32Array(ab0, 4, 1)[0] = 0.0;
      const ab1 = new ArrayBuffer(16); new Uint32Array(ab1, 0, 1)[0] = hair.totalPts; new Float32Array(ab1, 4, 1)[0] = 0.95;
      dev.queue.writeBuffer(uniZero, 0, ab0);
      dev.queue.writeBuffer(uniMove, 0, ab1);
      const bgZero = dev.createBindGroup({ layout: bgl, entries: [{ binding: 0, resource: { buffer: uniZero } }, { binding: 1, resource: { buffer: curBuf } }, { binding: 2, resource: { buffer: prevBuf } }] });
      const bgMove = dev.createBindGroup({ layout: bgl, entries: [{ binding: 0, resource: { buffer: uniMove } }, { binding: 1, resource: { buffer: curBuf } }, { binding: 2, resource: { buffer: prevBuf } }] });
      window.__t51Gpu = { curBuf, prevBuf, doMove: false, totalPts: hair.totalPts };

      v.addComputePass({
        id: 't51-strand-sim', stage: 'preShadow',
        execute(enc) {
          const cp = enc.beginComputePass({ label: 't51-strand-shift' });
          cp.setPipeline(pipe);
          cp.setBindGroup(0, window.__t51Gpu.doMove ? bgMove : bgZero);
          cp.dispatchWorkgroups(Math.ceil(hair.totalPts / 64), 1, 1);
          cp.end();
          window.__t51Gpu.doMove = false;
        },
      });
      v.setCamera({ eye: [0, 0, 3.6], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
      await v.whenReady();
      for (let i = 0; i < 3; i++) await v.advance(1 / 60, { waitGpu: true });
      await waitRaf();
      return { errs: errs.slice(), warns: warns.slice() };
    }
    // stage === 'gpuBufB'
    resetLogs();
    const q = v.renderer.device.queue;
    const origWrite = q.writeBuffer.bind(q);
    let strandCpuUploads = 0;
    q.writeBuffer = (buf, ...rest) => {
      if (buf === window.__t51Gpu.curBuf || buf === window.__t51Gpu.prevBuf) strandCpuUploads++;
      return origWrite(buf, ...rest);
    };
    window.__t51Gpu.doMove = true;
    try {
      await v.advance(1 / 60, { waitGpu: true });
    } finally {
      q.writeBuffer = origWrite;
    }
    await waitRaf();
    const mvGpuMoved = await readMvRegion(v, 330, 120, 440, 240);
    await v.advance(1 / 60, { waitGpu: true });
    const mvGpuRest = await readMvRegion(v, 330, 120, 440, 240);
    return { strandCpuUploads, mvGpuMoved, mvGpuRest, errs: errs.slice(), warns: warns.slice() };
  },

  // -------------------------------------------------------------------------
  // T5-2: 90°-side-lit hair lock casts 4-layer DOM transmittance shadow onto BOTH
  //       standard PBR plane AND defineMaterial skin cheek + half-density raises
  //       transmittance + ambient/IBL fill stays un-darkened
  // -------------------------------------------------------------------------
  async t52(mode) {
    // mode: 'none' | 'dense' | 'half' | 'ambientNone' | 'ambientDense'
    if (mode === 'none') {
      dispose(); resetLogs();
      const cheekMat = defineMaterial((b) => ({
        color: b.vec3(0.90, 0.72, 0.62),
        roughness: 0.65,
        metallic: 0.0,
      }), { id: 't52_cheek_field' });

      const sc = createScene({
        preset: 'studio',
        sunDir: [0.985, 0.174, 0.0], // 90° side light from +X
        sunIntensity: 4.5,
        ambientIntensity: 0.12,
        bloomStrength: 0,
        shadowStrength: 1.0,
        softboxes: [],
      });
      // Two receiver panels at x=-0.35 tilted -35° around Y so they face both +Z camera and +X 90° side sun
      sc.add('pbr_plane', makeQuad(1.3, 1.05), sc.addMaterial({
        id: 't52_pbr_plane', color: [0.88, 0.88, 0.88], roughness: 0.65, metallic: 0.0,
      }), { pos: [-0.35, 0.60, 0], rot: [0, 0.58, 0], castShadow: false, receiveShadow: true });
      sc.add('skin_cheek', makeQuad(1.3, 1.05), cheekMat, {
        pos: [-0.35, -0.60, 0], rot: [0, 0.58, 0], castShadow: false, receiveShadow: true,
      });

      v = await mountViewer(vp, sc, {
        preferredBackend: 'webgpu', strictBackend: true, quality: 'high',
        msaa: 1, ssao: false, ssgi: false, shadows: true, shadowSize: 1024, continuous: false, autoFrame: false,
      });
      hook(v);
      v.setCamera({ eye: [0, 0, 4.4], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
      await v.whenReady();
      for (let i = 0; i < 4; i++) await v.advance(1 / 60, { waitGpu: true });
      await waitRaf();
      return { errs: errs.slice(), warns: warns.slice() };
    }
    resetLogs();
    if (mode === 'dense' || mode === 'half') {
      const count = mode === 'dense' ? 48 : 24;
      const radius = mode === 'dense' ? 0.022 : 0.011;
      const lock = makeVerticalCurtainStrands(count, 10, 0.42, 0.72, -1.35, 1.55, -0.35, 0.35, radius);
      await v.removeStrands('hair_dom');
      await v.addStrands('hair_dom', {
        curvePositions: lock.curvePositions,
        curveRadii: lock.curveRadii,
        curveOffsets: lock.curveOffsets,
        color: [0.22, 0.14, 0.10],
        absorption: [0.75, 0.85, 0.92],
        domDensity: mode === 'dense' ? 1.0 : 0.45,
        roughness: 0.35,
        castShadow: true,
      });
      await v.whenReady();
      for (let i = 0; i < 4; i++) await v.advance(1 / 60, { waitGpu: true });
      await waitRaf();
      return { errs: errs.slice(), warns: warns.slice() };
    }
    if (mode === 'ambientNone' || mode === 'ambientDense') {
      v.setEnvironment({ sunIntensity: 0, ambientIntensity: 0.65 });
      if (mode === 'ambientNone') {
        await v.removeStrands('hair_dom');
      } else {
        const lock = makeVerticalCurtainStrands(48, 10, 0.42, 0.72, -1.35, 1.55, -0.35, 0.35, 0.022);
        await v.addStrands('hair_dom', {
          curvePositions: lock.curvePositions,
          curveRadii: lock.curveRadii,
          curveOffsets: lock.curveOffsets,
          color: [0.22, 0.14, 0.10],
          absorption: [0.75, 0.85, 0.92],
          roughness: 0.35,
          castShadow: true,
        });
      }
      await v.whenReady();
      for (let i = 0; i < 4; i++) await v.advance(1 / 60, { waitGpu: true });
      await waitRaf();
      return { errs: errs.slice(), warns: warns.slice() };
    }
    return { errs: ['unknown t52 mode'], warns: [] };
  },

  // -------------------------------------------------------------------------
  // T5-3: Skinned & defineMaterial wboit + softTips strands (0 errors & order invariance)
  // -------------------------------------------------------------------------
  async t53(order) {
    dispose(); resetLogs();
    const sc = createScene({
      preset: 'studio', sunElevation: 40, sunAzimuth: 20, sunIntensity: 2.2,
      ambientIntensity: 0.55, bloomStrength: 0, shadowStrength: 0, softboxes: [],
    });
    sc.add('bg', makeQuad(14, 10), sc.addMaterial({ color: [0.02, 0.02, 0.03], unlit: true }), { pos: [0, 0, -2.5] });
    sc.skins = [{ name: 'wboit_sk', jointCount: 1, jointMatrices: makeIdentityMat4() }];

    const skinMat = sc.addMaterial({
      id: 'wboit_skin_mat', color: [0.95, 0.20, 0.15], roughness: 0.4,
      opacity: 0.55, layer: 'wboit', doubleSided: true,
    });
    const fieldMat = defineMaterial((b) => ({
      color: b.vec3(0.15, 0.55, 0.98),
      roughness: 0.4,
      opacity: b.float(0.55),
    }), { id: 'wboit_field_mat', layer: 'wboit', doubleSided: true });

    const addSkin = () => {
      const o = sc.add('wboit_skinned', makeSkinnedQuad(1.8, 1.8), skinMat, { pos: [-0.28, 0, 0.25], layer: 'wboit' });
      o.skinIndex = 0;
    };
    const addField = () => {
      sc.add('wboit_field', makeQuad(1.8, 1.8), fieldMat, { pos: [0.28, 0, 0.05], layer: 'wboit' });
    };
    if (order === 'AB') { addSkin(); addField(); }
    else { addField(); addSkin(); }

    v = await mountViewer(vp, sc, {
      preferredBackend: 'webgpu', strictBackend: true, quality: 'high',
      msaa: 1, ssao: false, ssgi: false, shadows: false, continuous: false, autoFrame: false,
    });
    hook(v);
    const softHair = makeVerticalCurtainStrands(16, 8, -0.35, 0.35, -0.75, 0.75, 0.45, 0.45, 0.010);
    await v.addStrands('soft_tip_strands', {
      curvePositions: softHair.curvePositions,
      curveRadii: softHair.curveRadii,
      curveOffsets: softHair.curveOffsets,
      color: [0.95, 0.90, 0.35],
      roughness: 0.35,
      softTips: true,
      castShadow: false,
    });
    v.setCamera({ eye: [0, 0, 4.4], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
    await v.whenReady();
    for (let i = 0; i < 4; i++) await v.advance(1 / 60, { waitGpu: true });
    await waitRaf();
    return {
      order,
      wboitCount: v.renderer._world?.lists?.wboit?.length ?? -1,
      errs: errs.slice(),
      warns: warns.slice(),
    };
  },

  // -------------------------------------------------------------------------
  // T5-4A: defineMaterial normal output across WebGPU, WebGL 2, and Software
  // -------------------------------------------------------------------------
  async t54Normal(backend, tilted) {
    dispose(); resetLogs();
    // Flat quad facing +Z; bright point/directional light on the LEFT (-X, +Z).
    // With flat normal (0,0,1), the reflection misses camera (0,0,+4).
    // With tangent-space normal tilted strongly toward -X (-0.65, 0, 0.76), half-vector aligns -> bright specular!
    const mat = defineMaterial((b) => ({
      color: b.vec3(0.22, 0.24, 0.28),
      roughness: 0.14,
      metallic: 0.85,
      normal: tilted ? b.vec3(-0.55, 0.0, 0.835) : b.vec3(0.0, 0.0, 1.0),
    }), { id: tilted ? 't54_nrm_tilted' : 't54_nrm_flat' });

    const sc = createScene({
      preset: 'studio',
      sunDir: [-0.88, 0.0, 0.47], // strong left-grazing light so N=(-0.55,0,0.835) mirrors to V=(0,0,1)!
      sunIntensity: 5.5,
      ambientIntensity: 0.05,
      bloomStrength: 0,
      shadowStrength: 0,
      softboxes: [],
    });
    sc.add('spec_quad', makeQuad(2.4, 2.2), mat, { pos: [0, 0, 0] });

    v = await mountViewer(vp, sc, {
      preferredBackend: backend, strictBackend: true, quality: 'high',
      msaa: 1, ssao: false, ssgi: false, shadows: false, continuous: false, autoFrame: false,
    });
    hook(v);
    v.setCamera({ eye: [0, 0, 4.0], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
    await v.whenReady();
    for (let i = 0; i < 3; i++) await v.advance(1 / 60, { waitGpu: true });
    if (v.renderer?.render) v.renderer.render(v.getCamera(), 0, { force: true });
    await waitRaf();
    const glErr = v.backend === 'webgl2' ? v.renderer.gl.getError() : 0;
    return { backend: v.backend, tilted, glErr, errs: errs.slice(), warns: warns.slice() };
  },

  // -------------------------------------------------------------------------
  // T5-4B: Per-pixel SSSS sss (0.0 vs 1.0) blurs high-radius zone while keeping zero-radius zone sharp
  // -------------------------------------------------------------------------
  async t54Ssss(enableSsss) {
    dispose(); resetLogs();
    // Single skin quad split vertically by UV: top half (uv.y < 0.5) has sss=0.0, bottom half (uv.y >= 0.5) has sss=1.0!
    // Vertical shadow blocker casts a crisp vertical shadow edge straight down the middle of BOTH halves!
    const splitSkin = defineMaterial((b) => ({
      color: b.vec3(0.92, 0.72, 0.60),
      roughness: 0.55,
      metallic: 0.0,
      sss: b.step(b.float(0.5), b.uv.y), // 0.0 on top half (uv.y < 0.5 -> screen top since quad v=0 at top, v=1 at bottom!), 1.0 on bottom half!
    }), {
      id: 't54_split_skin',
      ssss: Boolean(enableSsss),
      ssssRadius: 0.032,
      ssssStrength: 1.0,
    });

    const sc = createScene({
      preset: 'studio', sunDir: [0.70, 0.0, 0.714], sunIntensity: 4.5,
      ambientIntensity: 0.06, bloomStrength: 0, shadowStrength: 0.98, softboxes: [],
    });
    sc.add('skin_panel', makeQuad(2.6, 2.4), splitSkin, { pos: [0, 0, 0], castShadow: false, receiveShadow: true });
    // Vertical blocker placed off to the right (x=1.4, z=1.4) so it stays completely outside the quad view while
    // casting a razor-sharp vertical shadow edge dead-center (x=0.03) across BOTH top (sss=0) and bottom (sss=1) halves!
    sc.add('shadow_bar', geom.bevelBox(0.45, 3.6, 0.25, 0.01, 1), sc.addMaterial({ color: [0.05, 0.05, 0.05], roughness: 0.95 }), {
      pos: [1.4, 0.0, 1.4], castShadow: true, receiveShadow: false,
    });

    v = await mountViewer(vp, sc, {
      preferredBackend: 'webgpu', strictBackend: true, quality: 'high',
      msaa: 1, ssao: false, ssgi: false, shadows: true, shadowSize: 1024, continuous: false, autoFrame: false,
    });
    hook(v);
    v.setCamera({ eye: [0, 0, 4.2], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
    await v.whenReady();
    for (let i = 0; i < 4; i++) await v.advance(1 / 60, { waitGpu: true });
    await waitRaf();
    return { ssss: Boolean(enableSsss), stencilActive: Boolean(v.renderer._stencilActive), errs: errs.slice(), warns: warns.slice() };
  },

  // -------------------------------------------------------------------------
  // T5-5: Unified single-slab MeshData.groups -> distinct per-group pickAt IDs on WebGPU, WebGL 2, Software
  // -------------------------------------------------------------------------
  async t55(backend) {
    dispose(); resetLogs();
    // Single-slab mesh with 3 side-by-side panels: left [-1.5..-0.55], center [-0.45..0.45], right [0.55..1.5]
    const spans = [[-1.5, -0.55], [-0.45, 0.45], [0.55, 1.5]];
    const pos = [], nrm = [], uv = [], idx = [], groups = [];
    const groupIds = ['grp_left', 'grp_center', 'grp_right'];
    const palette = [[0.92, 0.16, 0.16], [0.16, 0.88, 0.22], [0.16, 0.35, 0.95]];
    const sc = createScene({
      preset: 'studio', sunIntensity: 2.0, ambientIntensity: 0.5, bloomStrength: 0, shadowStrength: 0, softboxes: [],
    });
    const mats = palette.map((c, i) => sc.addMaterial({ id: 't55_m_' + i, color: c, unlit: true }));
    for (let g = 0; g < 3; g++) {
      const [x0, x1] = spans[g], b = g * 4;
      pos.push(x0, -0.85, 0, x1, -0.85, 0, x1, 0.85, 0, x0, 0.85, 0);
      for (let k = 0; k < 4; k++) { nrm.push(0, 0, 1); uv.push(k === 1 || k === 2 ? 1 : 0, k >= 2 ? 0 : 1); }
      idx.push(b, b + 1, b + 2, b, b + 2, b + 3);
      groups.push({ start: g * 6, count: 6, material: mats[g], id: groupIds[g] });
    }
    const slab = {
      positions: new Float32Array(pos),
      normals: new Float32Array(nrm),
      uvs: new Float32Array(uv),
      indices: new Uint16Array(idx),
      groups,
    };
    sc.add('unified_slab', slab, mats[0], { pos: [0, 0, 0], groups });

    v = await mountViewer(vp, sc, {
      preferredBackend: backend, strictBackend: true, quality: 'high',
      msaa: 1, ssao: false, ssgi: false, shadows: false, continuous: false, autoFrame: false,
    });
    hook(v);
    v.setCamera({ eye: [0, 0, 4.4], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
    await v.whenReady();
    for (let i = 0; i < 3; i++) await v.advance(1 / 60, { waitGpu: true });
    if (v.renderer?.render) v.renderer.render(v.getCamera(), 0, { force: true });
    await waitRaf();

    const pLeft = await v.pickAt(205, 180, { space: 'css' });
    const pCenter = await v.pickAt(320, 180, { space: 'css' });
    const pRight = await v.pickAt(435, 180, { space: 'css' });
    const glErr = v.backend === 'webgl2' ? v.renderer.gl.getError() : 0;
    return {
      backend: v.backend,
      glErr,
      picks: [
        { hit: pLeft?.hit, objectId: pLeft?.objectId, groupId: pLeft?.groupId ?? null, pickId: pLeft?.pickId },
        { hit: pCenter?.hit, objectId: pCenter?.objectId, groupId: pCenter?.groupId ?? null, pickId: pCenter?.pickId },
        { hit: pRight?.hit, objectId: pRight?.objectId, groupId: pRight?.groupId ?? null, pickId: pRight?.pickId },
      ],
      errs: errs.slice(),
      warns: warns.slice(),
    };
  },

  // -------------------------------------------------------------------------
  // T5-6: viewer.setPreSkin(true) + viewer.setTAAU(true) + viewer.resetHistory('hero')
  //       zeroes velocity spike across a teleport (and isolates other objects!)
  // -------------------------------------------------------------------------
  async t56() {
    dispose(); resetLogs();
    const sc = createScene({
      preset: 'studio', sunIntensity: 2.2, ambientIntensity: 0.45, bloomStrength: 0, shadowStrength: 0, softboxes: [],
    });
    const hero = sc.add('hero', makeSkinnedQuad(1.0, 1.0), sc.addMaterial({ color: [0.92, 0.35, 0.25], roughness: 0.4 }), { pos: [0, 0.55, 0] });
    const buddy = sc.add('buddy', makeSkinnedQuad(1.0, 1.0), sc.addMaterial({ color: [0.25, 0.65, 0.92], roughness: 0.4 }), { pos: [0, -0.65, 0] });
    hero.skinIndex = 0;
    buddy.skinIndex = 1;
    sc.skins = [
      { name: 'hero_sk', jointCount: 1, jointMatrices: makeIdentityMat4(-1.0, 0, 0) },
      { name: 'buddy_sk', jointCount: 1, jointMatrices: makeIdentityMat4(-1.0, 0, 0) },
    ];

    v = await mountViewer(vp, sc, {
      preferredBackend: 'webgpu', strictBackend: true, quality: 'high',
      msaa: 1, ssao: false, ssgi: false, shadows: false, continuous: false, autoFrame: false,
    });
    hook(v);
    v.setAutoRender?.(false);
    const hasForwarding = typeof v.setPreSkin === 'function' && typeof v.setTAAU === 'function' && typeof v.resetHistory === 'function'
      && typeof v.addStrands === 'function' && typeof v.updateStrands === 'function' && typeof v.removeStrands === 'function'
      && typeof v.setStrandBuffers === 'function';

    await v.setPreSkin(true);
    await v.setTAAU(true);
    v.setCamera({ eye: [0, 0, 4.8], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
    await v.whenReady();
    v.updateSkinMatrices(0, makeIdentityMat4(-1.0, 0, 0));
    v.updateSkinMatrices(1, makeIdentityMat4(-1.0, 0, 0));
    for (let i = 0; i < 4; i++) await v.advance(1 / 60, { waitGpu: true });

    // Control: teleport hero from x=-1.0 -> +1.0 WITHOUT resetHistory -> large velocity spike!
    v.updateSkinMatrices(0, makeIdentityMat4(1.0, 0, 0));
    await v.advance(1 / 60, { waitGpu: true });
    const mvTeleportNoReset = await readMvRegion(v, 395, 95, 455, 155);

    // Settle 2 frames at x=+1.0
    for (let i = 0; i < 2; i++) await v.advance(1 / 60, { waitGpu: true });
    const mvSettled = await readMvRegion(v, 395, 95, 455, 155);

    // Test: teleport hero from x=+1.0 -> -1.0 WITH viewer.resetHistory('hero'), while moving buddy -1.0 -> +0.2!
    v.updateSkinMatrices(0, makeIdentityMat4(-1.0, 0, 0));
    v.updateSkinMatrices(1, makeIdentityMat4(0.2, 0, 0));
    v.resetHistory('hero');
    await v.advance(1 / 60, { waitGpu: true });
    const mvTeleportWithReset = await readMvRegion(v, 185, 95, 245, 155);
    const mvBuddyStillMoving = await readMvRegion(v, 315, 215, 375, 275);

    // Global resetHistory() zeroes BOTH hero and buddy!
    v.updateSkinMatrices(0, makeIdentityMat4(1.0, 0, 0));
    v.updateSkinMatrices(1, makeIdentityMat4(-1.0, 0, 0));
    v.resetHistory();
    await v.advance(1 / 60, { waitGpu: true });
    const mvHeroGlobalReset = await readMvRegion(v, 395, 95, 455, 155);
    const mvBuddyGlobalReset = await readMvRegion(v, 185, 215, 245, 275);

    return {
      hasForwarding,
      mvTeleportNoReset,
      mvSettled,
      mvTeleportWithReset,
      mvBuddyStillMoving,
      mvHeroGlobalReset,
      mvBuddyGlobalReset,
      errs: errs.slice(),
      warns: warns.slice(),
    };
  },

  // -------------------------------------------------------------------------
  // T5-7: Held-pose skinned mesh caches sun shadow (0 unnecessary shadow draws)
  //       AND updates immediately on pose change or ctx.invalidateShadows()
  // -------------------------------------------------------------------------
  async t57(stage) {
    const countShadowPasses = async (fn) => {
      let shadowPasses = 0;
      const origBegin = GPUCommandEncoder.prototype.beginRenderPass;
      GPUCommandEncoder.prototype.beginRenderPass = function (desc) {
        const lbl = String(desc?.label ?? '').toLowerCase();
        if (lbl.startsWith('sun-shadow')) shadowPasses++;
        return origBegin.call(this, desc);
      };
      try {
        await fn();
      } finally {
        GPUCommandEncoder.prototype.beginRenderPass = origBegin;
      }
      return shadowPasses;
    };

    if (stage === 'steady') {
      dispose(); resetLogs();
      const sc = createScene({
        preset: 'studio', sunElevation: 26, sunAzimuth: 12, sunIntensity: 4.0,
        ambientIntensity: 0.14, bloomStrength: 0, shadowStrength: 0.96, softboxes: [],
      });
      sc.add('wall', makeQuad(7.5, 4.5), sc.addMaterial({ color: [0.92, 0.92, 0.92], roughness: 0.85 }), {
        pos: [0, 0, -1.6], castShadow: false, receiveShadow: true,
      });
      const caster = sc.add('skin_caster', makeSkinnedQuad(1.1, 1.3), sc.addMaterial({ color: [0.25, 0.55, 0.88], roughness: 0.45 }), {
        pos: [0, 0.25, 0.45], castShadow: true, receiveShadow: false,
      });
      caster.skinIndex = 0;
      sc.skins = [{ name: 't57_sk', jointCount: 1, jointMatrices: makeIdentityMat4(-0.9, 0, 0) }];

      v = await mountViewer(vp, sc, {
        preferredBackend: 'webgpu', strictBackend: true, quality: 'high',
        msaa: 1, ssao: false, ssgi: false, shadows: true, shadowSize: 1024, continuous: false, autoFrame: false,
      });
      hook(v);
      v.setCamera({ eye: [0, 0.15, 5.2], target: [0, 0, -0.4], fovDeg: 45 }, { immediate: true });
      await v.setPreSkin(true);
      await v.whenReady();
      // Warm up past default static shadow latch (latch=8) so held-pose caching settles!
      for (let i = 0; i < 12; i++) await v.advance(1 / 60, { waitGpu: true });
      await waitRaf();

      // Measure real GPU shadow passes across 3 held-pose steady frames -> MUST be 0!
      const steadyShadowPasses = await countShadowPasses(async () => {
        for (let i = 0; i < 3; i++) await v.advance(1 / 60, { waitGpu: true });
      });
      window.__t57CountShadow = countShadowPasses;
      return { steadyShadowPasses, errs: errs.slice(), warns: warns.slice() };
    }

    if (stage === 'poseChange') {
      resetLogs();
      // Move skinned pose by +1.8 m -> shadow MUST re-render immediately!
      const poseShadowPasses = await window.__t57CountShadow(async () => {
        v.updateSkinMatrices(0, makeIdentityMat4(0.9, 0, 0));
        await v.advance(1 / 60, { waitGpu: true });
      });
      await waitRaf();
      // Settle past latch again, then verify 0 steady passes AND ctx.invalidateShadows() immediate trigger!
      for (let i = 0; i < 12; i++) await v.advance(1 / 60, { waitGpu: true });
      const postPoseSteadyPasses = await window.__t57CountShadow(async () => {
        for (let i = 0; i < 3; i++) await v.advance(1 / 60, { waitGpu: true });
      });

      let invRequested = true;
      v.addComputePass({
        id: 't57-inv-pass', stage: 'preShadow',
        execute(_enc, ctx) {
          if (invRequested) {
            ctx.invalidateShadows?.();
            invRequested = false;
          }
        },
      });
      const invShadowPasses = await window.__t57CountShadow(async () => {
        await v.advance(1 / 60, { waitGpu: true });
      });
      v.removeCustomPass('t57-inv-pass');
      return { poseShadowPasses, postPoseSteadyPasses, invShadowPasses, errs: errs.slice(), warns: warns.slice() };
    }
    return { errs: ['unknown t57 stage'], warns: [] };
  },
};
window.__pr05Ready = true;
</script></body></html>`;

// ---------------------------------------------------------------------------
// Sequential Live RTX 3060 Test Runner
// ---------------------------------------------------------------------------
const shouldRun = (id) => !ONLY || ONLY.has(id.toUpperCase());
let allPass = true;
const summary = [];

function record(id, pass, detail) {
  if (!pass) allPass = false;
  summary.push({ id, pass: Boolean(pass), detail });
  console.log(`${pass ? 'PASS' : 'FAIL'} [${id}] ${JSON.stringify(detail)}`);
}

const srv = await serve({ pages: { '/__pr05.html': PR05_HTML } });
let chrome = null;
try {
  chrome = await openChrome({
    width: WIDTH,
    height: HEIGHT,
    dpr: 1,
    cpu: CPU,
    uncapped: true,
    gpuLock: true,
    lockLabel: 'pr05-gpu-rtx',
  });
  await chrome.goto(srv.url + '__pr05.html', 'window.__pr05Ready === true', 30000);

  if (shouldRun('T5-1')) {
    const r1m = await chrome.evaluate("window.__pr05.t51('scale1m')");
    const p1m = Buffer.from(await chrome.screenshot(), 'base64');
    const r2m = await chrome.evaluate("window.__pr05.t51('scale2m')");
    const p2m = Buffer.from(await chrome.screenshot(), 'base64');
    const st1m = regionStats(p1m, 40, 20, 600, 340, 14);
    const st2m = regionStats(p2m, 40, 20, 600, 340, 14);
    const scaleRatio = +(st2m.sumLuma / Math.max(1, st1m.sumLuma)).toFixed(3);

    const rRoot0 = await chrome.evaluate("window.__pr05.t51('root0')");
    const pRoot0 = Buffer.from(await chrome.screenshot(), 'base64');
    const rRootRot = await chrome.evaluate("window.__pr05.t51('rootRot')");
    const pRoot180 = Buffer.from(await chrome.screenshot(), 'base64');
    const rootRight0 = regionStats(pRoot0, 350, 115, 505, 245, 14);
    const rootLeft0 = regionStats(pRoot0, 135, 115, 290, 245, 14);
    const rootRight180 = regionStats(pRoot180, 350, 115, 505, 245, 14);
    const rootLeft180 = regionStats(pRoot180, 135, 115, 290, 245, 14);

    const rGpuA = await chrome.evaluate("window.__pr05.t51('gpuBufA')");
    const pGpuA = Buffer.from(await chrome.screenshot(), 'base64');
    const rGpuB = await chrome.evaluate("window.__pr05.t51('gpuBufB')");
    const pGpuB = Buffer.from(await chrome.screenshot(), 'base64');
    const gpuDiff = diffRegion(pGpuA, pGpuB, 140, 80, 500, 280, 8);
    const gpuRightA = regionStats(pGpuA, 325, 100, 445, 260, 14);
    const gpuRightB = regionStats(pGpuB, 325, 100, 445, 260, 14);

    const errs = [...r1m.errs, ...r2m.errs, ...rRoot0.errs, ...rRootRot.errs, ...rGpuA.errs, ...rGpuB.errs];
    const warns = [...r1m.warns, ...r2m.warns, ...rRoot0.warns, ...rRootRot.warns, ...rGpuA.warns, ...rGpuB.warns];
    const pass = Boolean(
      st1m.lit > 400 && st2m.lit > 100 && scaleRatio > 0.10 && scaleRatio < 0.72
      && rootRight0.luma > rootLeft0.luma + 10
      && rootLeft180.luma > rootRight180.luma + 10
      && !rRoot0.mvRest.missing && rRoot0.mvRest.maxMag < 1e-4
      && !rRootRot.mvMove.missing && rRootRot.mvMove.avgMag > 0.004 && rRootRot.mvMove.nonzero > 20
      && !rRootRot.mvStill.missing && rRootRot.mvStill.maxMag < 1e-4
      && rGpuB.strandCpuUploads === 0
      && gpuDiff.changed > 200 && gpuRightB.luma > gpuRightA.luma + 8
      && !rGpuB.mvGpuMoved.missing && rGpuB.mvGpuMoved.avgAbsVx > 0.005 && rGpuB.mvGpuMoved.nonzero > 20
      && !rGpuB.mvGpuRest.missing && rGpuB.mvGpuRest.maxMag < 1e-4
      && errs.length === 0 && warns.length === 0,
    );
    record('T5-1', pass, {
      scale: { lit1m: st1m.lit, lit2m: st2m.lit, sumLuma1m: st1m.sumLuma, sumLuma2m: st2m.sumLuma, scaleRatio },
      root: {
        right0: rootRight0.luma, left0: rootLeft0.luma, right180: rootRight180.luma, left180: rootLeft180.luma,
        mvRestMax: rRoot0.mvRest.maxMag, mvMoveAvg: rRootRot.mvMove.avgMag, mvMoveNz: rRootRot.mvMove.nonzero, mvStillMax: rRootRot.mvStill.maxMag,
      },
      gpuBuf: {
        strandCpuUploads: rGpuB.strandCpuUploads, gpuDiff, rightA: gpuRightA.luma, rightB: gpuRightB.luma,
        mvMovedAvgX: rGpuB.mvGpuMoved.avgAbsVx, mvMovedNz: rGpuB.mvGpuMoved.nonzero, mvRestMax: rGpuB.mvGpuRest.maxMag,
      },
      errs, warns,
    });
  }

  if (shouldRun('T5-2')) {
    const rNone = await chrome.evaluate("window.__pr05.t52('none')");
    const pNone = Buffer.from(await chrome.screenshot(), 'base64');
    const rDense = await chrome.evaluate("window.__pr05.t52('dense')");
    const pDense = Buffer.from(await chrome.screenshot(), 'base64');
    const rHalf = await chrome.evaluate("window.__pr05.t52('half')");
    const pHalf = Buffer.from(await chrome.screenshot(), 'base64');
    const rAmbNone = await chrome.evaluate("window.__pr05.t52('ambientNone')");
    const pAmbNone = Buffer.from(await chrome.screenshot(), 'base64');
    const rAmbDense = await chrome.evaluate("window.__pr05.t52('ambientDense')");
    const pAmbDense = Buffer.from(await chrome.screenshot(), 'base64');

    // Receiver regions (screen left-center: PBR plane upper, defineMaterial skin cheek lower)
    const pbrNone = regionStats(pNone, 235, 85, 315, 160);
    const pbrDense = regionStats(pDense, 235, 85, 315, 160);
    const pbrHalf = regionStats(pHalf, 235, 85, 315, 160);
    const cheekNone = regionStats(pNone, 235, 200, 315, 275);
    const cheekDense = regionStats(pDense, 235, 200, 315, 275);
    const cheekHalf = regionStats(pHalf, 235, 200, 315, 275);
    const ambNone = regionStats(pAmbNone, 235, 200, 315, 275);
    const ambDense = regionStats(pAmbDense, 235, 200, 315, 275);
    const ambDiff = diffRegion(pAmbNone, pAmbDense, 235, 200, 315, 275, 2);

    const errs = [...rNone.errs, ...rDense.errs, ...rHalf.errs, ...rAmbNone.errs, ...rAmbDense.errs];
    const warns = [...rNone.warns, ...rDense.warns, ...rHalf.warns, ...rAmbNone.warns, ...rAmbDense.warns];
    const pass = Boolean(
      pbrNone.luma > 40 && cheekNone.luma > 40
      && pbrDense.luma < pbrNone.luma * 0.85
      && cheekDense.luma < cheekNone.luma * 0.85
      && pbrHalf.luma > pbrDense.luma + 3 && pbrHalf.luma < pbrNone.luma - 1
      && cheekHalf.luma > cheekDense.luma + 3 && cheekHalf.luma < cheekNone.luma - 1
      && ambNone.luma > 8
      && Math.abs(ambDense.luma - ambNone.luma) <= 1.5 && ambDiff.maxCh <= 2
      && errs.length === 0 && warns.length === 0,
    );
    record('T5-2', pass, {
      pbr: { none: pbrNone.luma, half: pbrHalf.luma, dense: pbrDense.luma },
      cheek: { none: cheekNone.luma, half: cheekHalf.luma, dense: cheekDense.luma },
      ambientFill: { none: ambNone.luma, dense: ambDense.luma, diff: ambDiff },
      errs, warns,
    });
  }

  if (shouldRun('T5-3')) {
    const rAB = await chrome.evaluate("window.__pr05.t53('AB')");
    const pAB = Buffer.from(await chrome.screenshot(), 'base64');
    const rBA = await chrome.evaluate("window.__pr05.t53('BA')");
    const pBA = Buffer.from(await chrome.screenshot(), 'base64');
    // Overlap region of red skinned quad + blue field quad + yellow soft-tip strands
    const ovStats = regionStats(pAB, 275, 110, 365, 250, 12);
    const orderDiff = diffRegion(pAB, pBA, 240, 95, 400, 265, 3);
    const errs = [...rAB.errs, ...rBA.errs];
    const warns = [...rAB.warns, ...rBA.warns];
    const pass = Boolean(
      rAB.wboitCount >= 2 && rBA.wboitCount >= 2
      && ovStats.r > 25 && ovStats.b > 25
      && orderDiff.meanAbs <= 1.5 && orderDiff.maxCh <= 4
      && errs.length === 0 && warns.length === 0,
    );
    record('T5-3', pass, {
      wboitCount: [rAB.wboitCount, rBA.wboitCount],
      overlapRgb: [ovStats.r, ovStats.g, ovStats.b],
      orderDiff, errs, warns,
    });
  }

  if (shouldRun('T5-4')) {
    const normalResults = {};
    let normalAllOk = true;
    const allErrs = [], allWarns = [];
    for (const backend of ['webgpu', 'webgl2', 'software']) {
      const rFlat = await chrome.evaluate(`window.__pr05.t54Normal('${backend}', false)`);
      const pFlat = Buffer.from(await chrome.screenshot(), 'base64');
      const rTilt = await chrome.evaluate(`window.__pr05.t54Normal('${backend}', true)`);
      const pTilt = Buffer.from(await chrome.screenshot(), 'base64');
      const sFlat = regionStats(pFlat, 235, 100, 405, 260);
      const sTilt = regionStats(pTilt, 235, 100, 405, 260);
      const diff = diffRegion(pFlat, pTilt, 235, 100, 405, 260, 6);
      const bOk = Boolean(
        rFlat.backend === backend && rTilt.backend === backend
        && rFlat.glErr === 0 && rTilt.glErr === 0
        && sTilt.luma > sFlat.luma + 15
        && diff.changed > 500
        && rFlat.errs.length === 0 && rTilt.errs.length === 0
        && rFlat.warns.length === 0 && rTilt.warns.length === 0,
      );
      if (!bOk) normalAllOk = false;
      normalResults[backend] = { flatLuma: sFlat.luma, tiltLuma: sTilt.luma, diff, glErr: [rFlat.glErr, rTilt.glErr] };
      allErrs.push(...rFlat.errs, ...rTilt.errs);
      allWarns.push(...rFlat.warns, ...rTilt.warns);
    }

    // Part 4B: per-pixel SSSS scatter radius (top half sss=0 sharp, bottom half sss=1 blurred across shadow terminator)
    const rSsssOff = await chrome.evaluate('window.__pr05.t54Ssss(false)');
    const pSsssOff = Buffer.from(await chrome.screenshot(), 'base64');
    const rSsssOn = await chrome.evaluate('window.__pr05.t54Ssss(true)');
    const pSsssOn = Buffer.from(await chrome.screenshot(), 'base64');
    // Top half (sss=0.0): y ∈ [85, 160]; Bottom half (sss=1.0): y ∈ [200, 275]
    const topDiff = diffRegion(pSsssOff, pSsssOn, 210, 85, 430, 160, 3);
    const botDiff = diffRegion(pSsssOff, pSsssOn, 210, 200, 430, 275, 3);
    allErrs.push(...rSsssOff.errs, ...rSsssOn.errs);
    allWarns.push(...rSsssOff.warns, ...rSsssOn.warns);

    const ssssOk = Boolean(
      rSsssOn.stencilActive
      && botDiff.changed > 80 && botDiff.maxCh >= 8
      && topDiff.maxCh <= 2 && topDiff.changed === 0
      && rSsssOff.errs.length === 0 && rSsssOn.errs.length === 0
      && rSsssOff.warns.length === 0 && rSsssOn.warns.length === 0,
    );
    record('T5-4', normalAllOk && ssssOk, {
      normal: normalResults,
      ssss: { stencilActive: rSsssOn.stencilActive, topZeroSssDiff: topDiff, bottomFullSssDiff: botDiff },
      errs: allErrs, warns: allWarns,
    });
  }

  if (shouldRun('T5-5')) {
    const backendResults = {};
    let pickAllOk = true;
    const allErrs = [], allWarns = [];
    for (const backend of ['webgpu', 'webgl2', 'software']) {
      const r = await chrome.evaluate(`window.__pr05.t55('${backend}')`);
      const p = Buffer.from(await chrome.screenshot(), 'base64');
      const leftColor = regionStats(p, 185, 145, 225, 215);
      const centerColor = regionStats(p, 300, 145, 340, 215);
      const rightColor = regionStats(p, 415, 145, 455, 215);
      const [pL, pC, pR] = r.picks;
      const distinctPickIds = new Set([pL.pickId, pC.pickId, pR.pickId]).size === 3;
      const ids = [pL.groupId || pL.objectId, pC.groupId || pC.objectId, pR.groupId || pR.objectId];
      const expectedMatch = ids[0] === 'grp_left' && ids[1] === 'grp_center' && ids[2] === 'grp_right';
      const colorsOk = leftColor.r > leftColor.g + 40 && centerColor.g > centerColor.r + 40 && rightColor.b > rightColor.r + 40;
      const bOk = Boolean(
        r.backend === backend && r.glErr === 0
        && pL.hit && pC.hit && pR.hit
        && distinctPickIds && expectedMatch && colorsOk
        && r.errs.length === 0 && r.warns.length === 0,
      );
      if (!bOk) pickAllOk = false;
      backendResults[backend] = {
        picks: r.picks,
        rgb: [[leftColor.r, leftColor.g, leftColor.b], [centerColor.r, centerColor.g, centerColor.b], [rightColor.r, rightColor.g, rightColor.b]],
        glErr: r.glErr,
      };
      allErrs.push(...r.errs);
      allWarns.push(...r.warns);
    }
    record('T5-5', pickAllOk, { backends: backendResults, errs: allErrs, warns: allWarns });
  }

  if (shouldRun('T5-6')) {
    const r = await chrome.evaluate('window.__pr05.t56()');
    const pass = Boolean(
      r.hasForwarding
      && !r.mvTeleportNoReset.missing && r.mvTeleportNoReset.avgAbsVx > 0.04
      && !r.mvSettled.missing && r.mvSettled.maxMag < 1e-4
      && !r.mvTeleportWithReset.missing && r.mvTeleportWithReset.maxMag < 1e-4
      && !r.mvBuddyStillMoving.missing && r.mvBuddyStillMoving.avgAbsVx > 0.02
      && !r.mvHeroGlobalReset.missing && r.mvHeroGlobalReset.maxMag < 1e-4
      && !r.mvBuddyGlobalReset.missing && r.mvBuddyGlobalReset.maxMag < 1e-4
      && r.errs.length === 0 && r.warns.length === 0,
    );
    record('T5-6', pass, r);
  }

  if (shouldRun('T5-7')) {
    const rSteady = await chrome.evaluate("window.__pr05.t57('steady')");
    const pBefore = Buffer.from(await chrome.screenshot(), 'base64');
    const rPose = await chrome.evaluate("window.__pr05.t57('poseChange')");
    const pAfter = Buffer.from(await chrome.screenshot(), 'base64');
    // Wall shadow sits below/behind the hero quad
    const shadowDiff = diffRegion(pBefore, pAfter, 110, 180, 530, 325, 8);
    const errs = [...rSteady.errs, ...rPose.errs];
    const warns = [...rSteady.warns, ...rPose.warns];
    const pass = Boolean(
      rSteady.steadyShadowPasses === 0
      && rPose.poseShadowPasses >= 1
      && rPose.postPoseSteadyPasses === 0
      && rPose.invShadowPasses >= 1
      && shadowDiff.changed > 200
      && errs.length === 0 && warns.length === 0,
    );
    record('T5-7', pass, {
      steadyShadowPasses: rSteady.steadyShadowPasses,
      poseShadowPasses: rPose.poseShadowPasses,
      postPoseSteadyPasses: rPose.postPoseSteadyPasses,
      invShadowPasses: rPose.invShadowPasses,
      shadowDiff, errs, warns,
    });
  }

  const cdpLogs = chrome.logs.slice();
  record('CDP-LOGS', cdpLogs.length === 0, { logs: cdpLogs });
} finally {
  if (chrome) await chrome.close();
  await srv.close();
}

console.log(`PR05_RTX_ALL_PASS=${allPass} (${summary.filter((s) => s.pass).length}/${summary.length})`);
if (!allPass) process.exit(1);
