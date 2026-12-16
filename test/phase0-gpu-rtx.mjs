#!/usr/bin/env node
// Phase-0 Live RTX 3060 Hardware GPU Verification Runner (Gates T0-1 through T0-7)
// Runs real headless Chrome WebGPU sequentially under the cross-process GPU mutex (`scripts/chrome.mjs`).
// Proves every Phase-0 GPU contract via real GPU buffer/texture readbacks and rendered pixels (0 validation errors):
//   T0-1: `updateMeshVertices({ motionActive: true })` -> 0 Dawn error on `prevPosBuf` + nonzero `rt.mv` velocity
//   T0-2: 0.33 mm 9th-morph + 12-joint CSR mesh matches JS scalar oracle + morph-only blink emits exact `rt.mv`
//   T0-3: 90 deg rotated normal-mapped skinned mesh shades identically with pre-skin ON vs OFF (deformed worldTan loc 6)
//   T0-4: 5-group `MeshData.groups` skinned mesh dispatches `cs_pre_skin` ONCE + hiding char #1 causes 0 velocity spike on char #2
//   T0-5: `defineMaterial` portrait fields + `stencil` on `PreSkinSystem` (0 fallback warnings) + `preShadow` compute mutating `ctx.preSkinOutBuf`
//   T0-6: Lazy stencil-masked MRT Jimenez SSSS blurs diffuse across shadow terminator while keeping specular crisp & 0 bleed into stencil==0
//   T0-7: Two 24k-vert / 100-target heads under `forceBaseline: true` (128 MiB storage binding cap) render with 0 validation errors
//
// Usage:
//   node test/phase0-gpu-rtx.mjs                 run all 7 gates on live GPU
//   node test/phase0-gpu-rtx.mjs --only T0-1,T0-6  run a subset of gates
//   node test/phase0-gpu-rtx.mjs --cpu           run on SwiftShader software WebGPU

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

function regionStats(buf, x0, y0, x1, y1) {
  const a = decodePngRgba(buf);
  const rx0 = Math.max(0, x0), ry0 = Math.max(0, y0);
  const rx1 = Math.min(a.width, x1), ry1 = Math.min(a.height, y1);
  let r = 0, g = 0, b = 0, maxLuma = 0, minLuma = 255, n = 0;
  for (let y = ry0; y < ry1; y++) {
    for (let x = rx0; x < rx1; x++) {
      const i = (y * a.width + x) * 4;
      const cr = a.rgba[i], cg = a.rgba[i + 1], cb = a.rgba[i + 2];
      const l = 0.2126 * cr + 0.7152 * cg + 0.0722 * cb;
      r += cr; g += cg; b += cb;
      if (l > maxLuma) maxLuma = l;
      if (l < minLuma) minLuma = l;
      n++;
    }
  }
  const inv = 1 / Math.max(1, n);
  return {
    r: +(r * inv).toFixed(1),
    g: +(g * inv).toFixed(1),
    b: +(b * inv).toFixed(1),
    luma: +((0.2126 * r + 0.7152 * g + 0.0722 * b) * inv).toFixed(1),
    minLuma: +minLuma.toFixed(1),
    maxLuma: +maxLuma.toFixed(1),
  };
}

// ---------------------------------------------------------------------------
// Browser WebGPU Harness HTML (serves against local Gelatin /src/*)
// ---------------------------------------------------------------------------
const PHASE0_HTML = `<!doctype html>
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
  if (!dev || dev.__p0h) return;
  dev.__p0h = true;
  dev.addEventListener('uncapturederror', (e) => errs.push('uncaptured: ' + (e?.error?.message || e?.error)));
}

function dispose() {
  if (v) { try { v.dispose(); } catch { /* viewer already disposed */ } v = null; }
  vp.innerHTML = '';
}
function resetLogs() { errs.length = 0; warns.length = 0; }
const waitRaf = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));

// --- GPU Readback Helpers (strictly WebGPU 1.0 legal) ---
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
  if (!mvView) return { missing: true, count: 0, avgVx: 0, avgVy: 0, avgAbsVx: 0, avgAbsVy: 0, avgMag: 0, maxMag: 0 };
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

async function readGpuFloats(dev, srcBuf, byteOffset, floatCount) {
  const bytes = floatCount * 4;
  const stage = dev.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = dev.createCommandEncoder();
  enc.copyBufferToBuffer(srcBuf, byteOffset, stage, 0, bytes);
  dev.queue.submit([enc.finish()]);
  await stage.mapAsync(GPUMapMode.READ);
  const out = new Float32Array(stage.getMappedRange(0, bytes).slice(0));
  stage.unmap();
  stage.destroy();
  return out;
}

// --- Geometry & Transform Helpers ---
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

function makeIdentityMat4(tx = 0, ty = 0, tz = 0) {
  return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, tx, ty, tz, 1]);
}

function makeRotZMat4(rad, tx = 0, ty = 0, tz = 0) {
  const c = Math.cos(rad), s = Math.sin(rad);
  return new Float32Array([c, s, 0, 0, -s, c, 0, 0, 0, 0, 1, 0, tx, ty, tz, 1]);
}

function makeRgbaTex(w, h, fn, srgb = false) {
  const data = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const [r, g, b, a] = fn(x, y, w, h);
      const o = (y * w + x) * 4;
      data[o] = r; data[o + 1] = g; data[o + 2] = b; data[o + 3] = a;
    }
  }
  return { width: w, height: h, data, srgb };
}

function makeUvSphereGrid(segU, segV, radius = 0.9) {
  const vc = segU * segV;
  const positions = new Float32Array(vc * 3);
  const normals = new Float32Array(vc * 3);
  const uvs = new Float32Array(vc * 2);
  const tangents = new Float32Array(vc * 4);
  const joints = new Uint16Array(vc * 4);
  const weights = new Float32Array(vc * 4);
  for (let v = 0; v < segV; v++) {
    const phi = ((v + 0.5) / segV) * Math.PI;
    const sp = Math.sin(phi), cp = Math.cos(phi);
    for (let u = 0; u < segU; u++) {
      const th = (u / segU) * Math.PI * 2;
      const st = Math.sin(th), ct = Math.cos(th);
      const i = v * segU + u;
      const nx = sp * ct, ny = cp, nz = sp * st;
      positions[i * 3] = nx * radius; positions[i * 3 + 1] = ny * radius; positions[i * 3 + 2] = nz * radius;
      normals[i * 3] = nx; normals[i * 3 + 1] = ny; normals[i * 3 + 2] = nz;
      uvs[i * 2] = u / segU; uvs[i * 2 + 1] = v / segV;
      tangents[i * 4] = -st; tangents[i * 4 + 1] = 0; tangents[i * 4 + 2] = ct; tangents[i * 4 + 3] = 1;
      joints[i * 4] = 0;
      weights[i * 4] = 1;
    }
  }
  const indices = new Uint32Array((segV - 1) * segU * 6);
  let k = 0;
  for (let v = 0; v < segV - 1; v++) {
    for (let u = 0; u < segU; u++) {
      const u1 = (u + 1) % segU;
      const a = v * segU + u, b = v * segU + u1, c = (v + 1) * segU + u, d = (v + 1) * segU + u1;
      indices[k++] = a; indices[k++] = b; indices[k++] = c;
      indices[k++] = b; indices[k++] = d; indices[k++] = c;
    }
  }
  return { positions, normals, uvs, tangents, joints, weights, indices, vertexCount: vc };
}

// Independent JS scalar oracle for CSR variable-weight LBS + sparse CSR morphs
function evalCsrScalarOracle(mesh, jointMatrices, morphWeights) {
  const vc = Math.floor(mesh.positions.length / 3);
  const out = new Float32Array(vc * 3);
  for (let i = 0; i < vc; i++) {
    let lx = mesh.positions[i * 3], ly = mesh.positions[i * 3 + 1], lz = mesh.positions[i * 3 + 2];
    if (mesh.morphOffsets && morphWeights) {
      const m0 = mesh.morphOffsets[i], m1 = mesh.morphOffsets[i + 1];
      for (let m = m0; m < m1; m++) {
        const tid = mesh.morphTargetIds[m];
        const w = morphWeights[tid] ?? 0;
        if (Math.abs(w) > 1e-8) {
          lx += mesh.morphPosDeltas[m * 3] * w;
          ly += mesh.morphPosDeltas[m * 3 + 1] * w;
          lz += mesh.morphPosDeltas[m * 3 + 2] * w;
        }
      }
    }
    const s0 = mesh.skinOffsets[i], s1 = mesh.skinOffsets[i + 1];
    let wSum = 0;
    for (let s = s0; s < s1; s++) wSum += mesh.skinJointWeights[s];
    if (wSum <= 1e-6) {
      out[i * 3] = lx; out[i * 3 + 1] = ly; out[i * 3 + 2] = lz;
      continue;
    }
    const iw = 1 / wSum;
    let px = 0, py = 0, pz = 0;
    for (let s = s0; s < s1; s++) {
      const j = mesh.skinJointIds[s];
      const w = mesh.skinJointWeights[s] * iw;
      const o = j * 16;
      const m = jointMatrices;
      px += (m[o] * lx + m[o + 4] * ly + m[o + 8] * lz + m[o + 12]) * w;
      py += (m[o + 1] * lx + m[o + 5] * ly + m[o + 9] * lz + m[o + 13]) * w;
      pz += (m[o + 2] * lx + m[o + 6] * ly + m[o + 10] * lz + m[o + 14]) * w;
    }
    out[i * 3] = px; out[i * 3 + 1] = py; out[i * 3 + 2] = pz;
  }
  return out;
}

window.__p0 = {
  // -------------------------------------------------------------------------
  // T0-1: updateMeshVertices({ motionActive: true }) -> 0 Dawn errors + nonzero rt.mv
  // -------------------------------------------------------------------------
  async t01() {
    dispose(); resetLogs();
    const quad = makeQuad(2.4, 2.4);
    const sc = createScene({ preset: 'studio', sunIntensity: 2.0, ambientIntensity: 0.4, bloomStrength: 0, shadowStrength: 0 });
    sc.add('dyn_quad', quad, sc.addMaterial({ color: [0.85, 0.35, 0.25], roughness: 0.4 }), { pos: [0, 0, 0] });
    v = await mountViewer(vp, sc, {
      preferredBackend: 'webgpu', strictBackend: true, quality: 'high',
      msaa: 1, ssao: false, ssgi: false, shadows: false, continuous: false, autoFrame: false,
    });
    hook(v);
    v.setCamera({ eye: [0, 0, 4.2], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
    v.renderer.requestMotionVectors(true);
    await v.whenReady();
    for (let i = 0; i < 3; i++) await v.advance(1 / 60, { waitGpu: true });
    const mvRest = await readMvRegion(v, 280, 140, 360, 220);

    const shifted = Float32Array.from(quad.positions);
    for (let i = 0; i < shifted.length; i += 3) shifted[i] += 0.42;
    const updOk = v.updateMeshVertices('dyn_quad', { positions: shifted }, { motionActive: true });
    await v.advance(1 / 60, { waitGpu: true });
    const mvMoved = await readMvRegion(v, 310, 140, 390, 220);

    // Stopped updateMeshVertices static frame reset: next frame with NO vertex edit must emit 0 velocity!
    await v.advance(1 / 60, { waitGpu: true });
    const mvStopped = await readMvRegion(v, 310, 140, 390, 220);

    // Exercise setTAAU(true) live on RTX 3060 with zero Dawn errors
    await v.renderer.setTAAU(true);
    await v.whenReady();
    await v.advance(1 / 60, { waitGpu: true });
    await waitRaf();
    return { updOk, mvRest, mvMoved, mvStopped, errs: errs.slice(), warns: warns.slice() };
  },

  // -------------------------------------------------------------------------
  // T0-2: 0.33 mm 9th-morph + 12-joint CSR oracle parity + morph-only blink rt.mv
  // -------------------------------------------------------------------------
  async t02() {
    dispose(); resetLogs();
    // 8 vertices: 0..3 left panel (stationary, joint 0, 0 morphs), 4..7 right panel (12 joints + 9 sparse CSR morphs)
    const positions = new Float32Array([
      -1.5, -0.9, 0,  -0.25, -0.9, 0,  -0.25, 0.9, 0,  -1.5, 0.9, 0,
       0.25, -0.9, 0,  1.5,  -0.9, 0,   1.5,  0.9, 0,   0.25, 0.9, 0,
    ]);
    const normals = new Float32Array([
      0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1,
      0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1,
    ]);
    const uvs = new Float32Array([0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0]);
    const indices = new Uint16Array([0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]);

    // 12-joint CSR skinning on right panel (verts 4..7), 1-joint identity on left panel (verts 0..3)
    const w12 = [0.16, 0.14, 0.12, 0.10, 0.09, 0.08, 0.07, 0.06, 0.06, 0.05, 0.04, 0.03]; // sum = 1.0
    const skinOffsets = new Uint32Array(9);
    const sIds = [], sWts = [];
    const fallbackJ = new Uint16Array(8 * 4);
    const fallbackW = new Float32Array(8 * 4);
    for (let i = 0; i < 8; i++) {
      skinOffsets[i] = sIds.length;
      if (i < 4) {
        sIds.push(0); sWts.push(1.0);
        fallbackJ[i * 4] = 0; fallbackW[i * 4] = 1.0;
      } else {
        for (let j = 0; j < 12; j++) { sIds.push(j); sWts.push(w12[j]); }
        for (let k = 0; k < 4; k++) { fallbackJ[i * 4 + k] = k; fallbackW[i * 4 + k] = w12[k] / (w12[0] + w12[1] + w12[2] + w12[3]); }
      }
    }
    skinOffsets[8] = sIds.length;

    // 9 sparse CSR morph targets on right panel (verts 4..7); target 8 (9th active!) has exact 0.33 mm (0.00033 m) Y delta on vert 4 + blink delta on target 9
    // Also give targets 0..7 distinct small deltas (0.002..0.009 m) so all 9 targets [0..8] are active simultaneously (> 8 limit!).
    const morphOffsets = new Uint32Array(9);
    const mTids = [], mPos = [], mNrm = [];
    for (let i = 0; i < 8; i++) {
      morphOffsets[i] = mTids.length;
      if (i >= 4) {
        for (let t = 0; t < 8; t++) {
          mTids.push(t);
          mPos.push(0.001 * (t + 1), 0.0005 * (t + 1), 0);
          mNrm.push(0, 0, 0);
        }
        // Target 8 (the 9th active morph target): exact 0.33 mm (0.00033 m) on Y!
        mTids.push(8);
        mPos.push(0, 0.00033, 0);
        mNrm.push(0, 0, 0);
        // Target 9 (blink morph for motion-vector test): large +0.40 m Y shift!
        mTids.push(9);
        mPos.push(0, 0.40, 0);
        mNrm.push(0, 0, 0);
      }
    }
    morphOffsets[8] = mTids.length;

    const mesh = {
      positions, normals, uvs, indices,
      joints: fallbackJ, weights: fallbackW,
      skinOffsets, skinJointIds: new Uint32Array(sIds), skinJointWeights: new Float32Array(sWts),
      morphOffsets, morphTargetIds: new Uint32Array(mTids),
      morphPosDeltas: new Float32Array(mPos), morphNormDeltas: new Float32Array(mNrm),
      morphTargetCount: 10,
    };

    // Build 12 unequal transform matrices (joint 0 is identity so left panel stays fixed)
    const jointMats = new Float32Array(12 * 16);
    jointMats.set(makeIdentityMat4(0, 0, 0), 0);
    for (let j = 1; j < 12; j++) {
      const ang = (j - 6) * 0.045;
      const tx = (j % 3 - 1) * 0.04;
      const ty = (j * 0.015) - 0.08;
      jointMats.set(makeRotZMat4(ang, tx, ty, 0), j * 16);
    }

    const sc = createScene({ preset: 'studio', sunIntensity: 2.0, ambientIntensity: 0.4, bloomStrength: 0, shadowStrength: 0 });
    const obj = sc.add('csr_rig', mesh, sc.addMaterial({ color: [0.3, 0.78, 0.95], roughness: 0.45 }), { pos: [0, 0, 0] });
    obj.skinIndex = 0;
    obj.morphWeights = new Float32Array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0]);
    sc.skins = [{ name: 'csr_skin_12', jointCount: 12, jointMatrices: Float32Array.from(jointMats) }];

    v = await mountViewer(vp, sc, {
      preferredBackend: 'webgpu', strictBackend: true, quality: 'high',
      msaa: 1, ssao: false, ssgi: false, shadows: false, continuous: false, autoFrame: false,
    });
    hook(v);
    v.setCamera({ eye: [0, 0, 4.8], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
    await v.renderer.setPreSkin(true);
    v.renderer.requestMotionVectors(true);

    // Capture PreSkin buffer + slot via preSkinOut.slotOf(id) + generation
    let preSkinBufRef = null;
    let preSkinSlotRef = null;
    let preSkinGen = 0;
    v.addComputePass({
      id: 't02-probe', stage: 'preShadow',
      execute(_enc, ctx) {
        preSkinBufRef = ctx.preSkinOutBuf ?? null;
        preSkinSlotRef = ctx.preSkinOut?.slotOf?.('csr_rig') ?? ctx.getPreSkinSlot?.('csr_rig') ?? null;
        preSkinGen = ctx.preSkinOut?.generation ?? preSkinSlotRef?.generation ?? 0;
      },
    });
    await v.whenReady();
    await v.renderer._preSkin?.ensureCsr?.();
    v.updateSkinMatrices(0, jointMats);

    // Frame A: targets 0..7 = 1.0, target 8 (9th) = 0.0, target 9 = 0.0
    const wA = new Float32Array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0]);
    v.updateMorphWeights('csr_rig', wA);
    await v.advance(1 / 60, { waitGpu: true });
    await v.advance(1 / 60, { waitGpu: true });
    if (!preSkinBufRef || !preSkinSlotRef) {
      return { missingPreSkinHook: true, hasBuf: Boolean(preSkinBufRef), slot: preSkinSlotRef, errs: errs.slice(), warns: warns.slice() };
    }
    const slotOff = typeof preSkinSlotRef === 'number' ? preSkinSlotRef : (preSkinSlotRef.offset ?? preSkinSlotRef.baseVertex ?? 0);
    const slotOk = Boolean(preSkinSlotRef.stride === 48 && preSkinSlotRef.buffer === preSkinBufRef && preSkinGen >= 1);
    const gpuA = await readGpuFloats(v.renderer.device, preSkinBufRef, slotOff * 48, 8 * 12);

    // Frame B: activate 9th morph (target 8 = 1.0 -> exact 0.33 mm Y delta!) with identical joints
    const wB = new Float32Array([1, 1, 1, 1, 1, 1, 1, 1, 1, 0]);
    v.updateMorphWeights('csr_rig', wB);
    await v.advance(1 / 60, { waitGpu: true });
    const gpuB = await readGpuFloats(v.renderer.device, preSkinBufRef, slotOff * 48, 8 * 12);

    const oracleB = evalCsrScalarOracle(mesh, jointMats, wB);
    const oracleA = evalCsrScalarOracle(mesh, jointMats, wA);
    let maxOracleErr = 0;
    for (let i = 0; i < 8; i++) {
      const gx = gpuB[i * 12], gy = gpuB[i * 12 + 1], gz = gpuB[i * 12 + 2];
      const err = Math.hypot(gx - oracleB[i * 3], gy - oracleB[i * 3 + 1], gz - oracleB[i * 3 + 2]);
      if (err > maxOracleErr) maxOracleErr = err;
    }
    const gpuDelta9 = Math.hypot(gpuB[4 * 12] - gpuA[4 * 12], gpuB[4 * 12 + 1] - gpuA[4 * 12 + 1], gpuB[4 * 12 + 2] - gpuA[4 * 12 + 2]);
    const oraDelta9 = Math.hypot(oracleB[4 * 3] - oracleA[4 * 3], oracleB[4 * 3 + 1] - oracleA[4 * 3 + 1], oracleB[4 * 3 + 2] - oracleA[4 * 3 + 2]);
    const delta9Err = Math.abs(gpuDelta9 - oraDelta9);

    // Frame C: morph-only blink with FIXED joints (target 9: 0 -> 1) -> check rt.mv on stationary left vs moving right panel!
    const wC = new Float32Array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1]);
    v.updateMorphWeights('csr_rig', wC);
    await v.advance(1 / 60, { waitGpu: true });
    await waitRaf();
    const mvLeftStationary = await readMvRegion(v, 185, 140, 265, 220);
    const mvRightBlink = await readMvRegion(v, 385, 120, 465, 200);
    v.removeCustomPass('t02-probe');

    // Sub-test 2B: Opposite-eye-blink two-head isolation (2 separate instances sharing the EXACT SAME MeshData!)
    const sharedMesh = makeQuad(1.3, 1.3);
    sharedMesh.joints = new Uint16Array(16);
    sharedMesh.weights = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);
    sharedMesh.morphTargets = [{
      positions: new Float32Array([0, 0.35, 0, 0, 0.35, 0, 0, 0.35, 0, 0, 0.35, 0]),
      normals: new Float32Array(12),
    }];
    const sc2 = createScene({ preset: 'studio', sunIntensity: 2.0, ambientIntensity: 0.4, bloomStrength: 0, shadowStrength: 0 });
    const hA = sc2.add('headA', sharedMesh, sc2.addMaterial({ color: [0.9, 0.55, 0.45], roughness: 0.45 }), { pos: [-1.2, 0, 0] });
    const hB = sc2.add('headB', sharedMesh, sc2.addMaterial({ color: [0.45, 0.72, 0.9], roughness: 0.45 }), { pos: [1.2, 0, 0] });
    hA.skinIndex = 0; hB.skinIndex = 1;
    hA.morphWeights = new Float32Array([0]); hB.morphWeights = new Float32Array([0]);
    sc2.skins = [
      { name: 'skA', jointCount: 1, jointMatrices: makeIdentityMat4() },
      { name: 'skB', jointCount: 1, jointMatrices: makeIdentityMat4() },
    ];
    await v.setScene(sc2, { autoFrame: false });
    v.setCamera({ eye: [0, 0, 4.8], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
    await v.whenReady();
    for (let i = 0; i < 3; i++) await v.advance(1 / 60, { waitGpu: true });
    // Blink headA ONLY -> headA must move, headB must stay 0!
    v.updateMorphWeights('headA', new Float32Array([1]));
    await v.advance(1 / 60, { waitGpu: true });
    const mvHeadABlink = await readMvRegion(v, 190, 125, 250, 185);
    const mvHeadBStill = await readMvRegion(v, 390, 150, 450, 210);
    // Now settle headA and blink headB ONLY -> headA must be 0, headB must move!
    v.updateMorphWeights('headB', new Float32Array([1]));
    await v.advance(1 / 60, { waitGpu: true });
    const mvHeadAStill = await readMvRegion(v, 190, 125, 250, 185);
    const mvHeadBBlink = await readMvRegion(v, 390, 125, 450, 185);

    return {
      slotOk,
      preSkinGen,
      maxOracleErr: +maxOracleErr.toFixed(6),
      gpuDelta9: +gpuDelta9.toFixed(6),
      oraDelta9: +oraDelta9.toFixed(6),
      delta9Err: +delta9Err.toFixed(6),
      mvLeftStationary,
      mvRightBlink,
      twoHead: { mvHeadABlink, mvHeadBStill, mvHeadAStill, mvHeadBBlink },
      errs: errs.slice(),
      warns: warns.slice(),
    };
  },

  // -------------------------------------------------------------------------
  // T0-3: 90 deg rotated normal-mapped skinned mesh (PreSkin OFF vs ON parity)
  // -------------------------------------------------------------------------
  async t03(stage) {
    if (stage === 'off') {
      dispose(); resetLogs();
      // Asymmetric directional normal map tilted strongly toward +T (rg=[250, 128])
      // Under +90 deg Z rotation, rest tangent +X rotates to +Y (toward overhead sun -> bright!)
      // If tangent was NOT rotated, +T stays +X (perpendicular to overhead sun -> dark!).
      const nrmTex = makeRgbaTex(32, 32, () => [248, 128, 145, 255], false);
      const albTex = makeRgbaTex(16, 16, () => [225, 225, 225, 255], true);
      const quad = makeQuad(2.4, 2.4);
      quad.joints = new Uint16Array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
      quad.weights = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);
      const rot90 = makeRotZMat4(Math.PI * 0.5);
      const sc = createScene({ preset: 'studio', sunIntensity: 0, ambientIntensity: 0.04, bloomStrength: 0, shadowStrength: 0, softboxes: [] });
      const obj = sc.add('tan_quad', quad, sc.addMaterial({
        color: [1, 1, 1], roughness: 0.55, metallic: 0.0,
        baseColorTexture: albTex, normalTexture: nrmTex, normalStrength: 1.0,
      }), { pos: [0, 0, 0] });
      obj.skinIndex = 0;
      sc.skins = [{ name: 'rot90_skin', jointCount: 1, jointMatrices: Float32Array.from(rot90) }];
      sc.addLight({ type: 'point', pos: [0, 4.5, 2.2], color: [1, 0.96, 0.9], intensity: 55, range: 18 });

      v = await mountViewer(vp, sc, {
        preferredBackend: 'webgpu', strictBackend: true, quality: 'high',
        msaa: 1, ssao: false, ssgi: false, shadows: false, continuous: false, autoFrame: false,
      });
      hook(v);
      v.setCamera({ eye: [0, 0, 4.2], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
      await v.whenTexturesReady();
      await v.renderer.setPreSkin(false);
      v.updateSkinMatrices(0, rot90);
      for (let i = 0; i < 4; i++) await v.advance(1 / 60, { waitGpu: true });
      await waitRaf();
      window.__t03Rot90 = rot90;
      return { errs: errs.slice(), warns: warns.slice() };
    } else {
      resetLogs();
      await v.renderer.setPreSkin(true);
      await v.whenReady();
      v.updateSkinMatrices(0, window.__t03Rot90);
      for (let i = 0; i < 4; i++) await v.advance(1 / 60, { waitGpu: true });
      await waitRaf();
      return { errs: errs.slice(), warns: warns.slice() };
    }
  },

  // -------------------------------------------------------------------------
  // T0-4: 5-group skinned mesh dispatches cs_pre_skin ONCE + hiding char #1 -> 0 velocity spike on char #2
  // -------------------------------------------------------------------------
  async t04() {
    dispose(); resetLogs();
    // Build char1: 5 horizontal quad strips sharing 1 skinned MeshData with 5 MeshData.groups
    const pos = [], nrm = [], uv = [], jts = [], wts = [], idx = [], groups = [];
    for (let g = 0; g < 5; g++) {
      const y0 = -1.0 + g * 0.4, y1 = y0 + 0.4;
      const base = g * 4;
      pos.push(-0.7, y0, 0, 0.7, y0, 0, 0.7, y1, 0, -0.7, y1, 0);
      for (let k = 0; k < 4; k++) {
        nrm.push(0, 0, 1);
        uv.push(k === 1 || k === 2 ? 1 : 0, k >= 2 ? 0 : 1);
        jts.push(0, 0, 0, 0);
        wts.push(1, 0, 0, 0);
      }
      idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
      groups.push({ start: g * 6, count: 6, materialIndex: g });
    }
    const char1Mesh = {
      positions: new Float32Array(pos), normals: new Float32Array(nrm), uvs: new Float32Array(uv),
      joints: new Uint16Array(jts), weights: new Float32Array(wts), indices: new Uint16Array(idx),
      groups,
    };
    const char2Mesh = makeQuad(1.4, 2.0);
    char2Mesh.joints = new Uint16Array(16);
    char2Mesh.weights = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);

    const sc = createScene({ preset: 'studio', sunIntensity: 2.0, ambientIntensity: 0.4, bloomStrength: 0, shadowStrength: 0 });
    const palette = [[0.95, 0.15, 0.15], [0.95, 0.65, 0.1], [0.15, 0.85, 0.25], [0.15, 0.55, 0.95], [0.75, 0.2, 0.9]];
    const mats = palette.map((c, i) => sc.addMaterial({ id: 'g5_' + i, color: c, unlit: true }));
    const m2 = sc.addMaterial({ id: 'char2_mat', color: [0.8, 0.85, 0.9], roughness: 0.45 });
    const o1 = sc.add('char1', char1Mesh, mats[0], {
      pos: [-1.35, 0, 0],
      groups: groups.map((gr, i) => ({ start: gr.start, count: gr.count, material: mats[i] })),
    });
    o1.skinIndex = 0;
    const o2 = sc.add('char2', char2Mesh, m2, { pos: [1.35, 0, 0] });
    o2.skinIndex = 1;
    sc.skins = [
      { name: 'skin_c1', jointCount: 1, jointMatrices: makeIdentityMat4() },
      { name: 'skin_c2', jointCount: 1, jointMatrices: makeIdentityMat4() },
    ];

    v = await mountViewer(vp, sc, {
      preferredBackend: 'webgpu', strictBackend: true, quality: 'high',
      msaa: 1, ssao: false, ssgi: false, shadows: false, continuous: false, autoFrame: false,
    });
    hook(v);
    v.setCamera({ eye: [0, 0, 5.2], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
    await v.renderer.setPreSkin(true);
    v.renderer.requestMotionVectors(true);
    await v.whenReady();

    // Warm up 2 frames
    for (let i = 0; i < 2; i++) await v.advance(1 / 60, { waitGpu: true });

    // Count exact GPU compute dispatches in a single frame with both characters visible (char1 has 5 groups, char2 has 1)
    let computeDispatchesInFrame = 0;
    const origDispatch = GPUComputePassEncoder.prototype.dispatchWorkgroups;
    GPUComputePassEncoder.prototype.dispatchWorkgroups = function (...args) {
      computeDispatchesInFrame++;
      return origDispatch.apply(this, args);
    };
    try {
      await v.advance(1 / 60, { waitGpu: true });
    } finally {
      GPUComputePassEncoder.prototype.dispatchWorkgroups = origDispatch;
    }
    const dispatchedVerts = v.renderer._preSkin?.dispatchedVerts ?? -1;

    // Now hide char1 for 1 frame and verify char2 suffers ZERO motion-vector velocity spike!
    v.setVisible('char1', false);
    await v.advance(1 / 60, { waitGpu: true });
    const mvChar2AfterHide = await readMvRegion(v, 390, 120, 480, 240);

    // Show char1 again -> BOTH char1 and char2 must suffer ZERO stale velocity spike!
    v.setVisible('char1', true);
    await v.advance(1 / 60, { waitGpu: true });
    await waitRaf();
    const mvChar1AfterShow = await readMvRegion(v, 160, 120, 250, 240);
    const mvChar2AfterShow = await readMvRegion(v, 390, 120, 480, 240);
    return {
      computeDispatchesInFrame,
      dispatchedVerts,
      expectedVerts: 20 + 4,
      mvChar2AfterHide,
      mvChar1AfterShow,
      mvChar2AfterShow,
      errs: errs.slice(),
      warns: warns.slice(),
    };
  },

  // -------------------------------------------------------------------------
  // T0-5: defineMaterial portrait fields + stencil on PreSkinSystem (0 warnings) + preShadow compute mutating preSkinOutBuf
  // -------------------------------------------------------------------------
  async t05(stage) {
    if (stage === 'A') {
      dispose(); resetLogs();
      let fieldInputsFound = null;
      const portraitMat = defineMaterial((b) => {
        const tan = b.tangent ?? b.worldTan ?? null;
        const uv1 = b.uv1 ?? null;
        const lpos = b.localPos ?? null;
        fieldInputsFound = { hasTangent: Boolean(tan), hasUv1: Boolean(uv1), hasLocalPos: Boolean(lpos) };
        const base = tan && uv1 && lpos
          ? b.vec3(
              tan.x.abs().mul(0.55).add(0.25),
              uv1.x.mul(0.5).add(0.2),
              lpos.y.abs().mul(0.5).add(0.2),
            )
          : b.color('#ff00ff');
        return {
          color: base,
          roughness: 0.35,
          metallic: 0.0,
          clearcoat: 0.45,
          clearcoatRoughness: 0.18,
          specular: 0.65,
          sheenColor: b.vec3(0.4, 0.35, 0.3),
          sheenRoughness: 0.4,
          sss: 0.3,
        };
      }, {
        id: 'p0_portrait_mat',
        stencil: { reference: 1, passOp: 'replace', writeMask: 0xff, compare: 'always' },
      });

      const heroQuad = makeQuad(1.4, 1.4);
      heroQuad.joints = new Uint16Array(16);
      heroQuad.weights = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);
      const sc = createScene({
        preset: 'studio', sunElevation: 28, sunAzimuth: 15, sunIntensity: 3.2,
        ambientIntensity: 0.15, bloomStrength: 0, shadowStrength: 0.95, softboxes: [],
      });
      sc.add('shadow_wall', makeQuad(7.5, 4.5), sc.addMaterial({ color: [0.92, 0.92, 0.92], roughness: 0.85 }), { pos: [0, 0, -1.6], castShadow: false, receiveShadow: true });
      const hero = sc.add('hero_skin', heroQuad, portraitMat, { pos: [-0.6, 0, 0.4], castShadow: true, receiveShadow: false });
      hero.skinIndex = 0;
      sc.skins = [{ name: 'hero_sk', jointCount: 1, jointMatrices: makeIdentityMat4() }];

      v = await mountViewer(vp, sc, {
        preferredBackend: 'webgpu', strictBackend: true, quality: 'high',
        msaa: 1, ssao: false, ssgi: false, shadows: true, shadowSize: 1024, continuous: false, autoFrame: false,
      });
      hook(v);
      v.setCamera({ eye: [0, 0.2, 5.4], target: [0, 0, -0.4], fovDeg: 46 }, { immediate: true });
      await v.renderer.setPreSkin(true);
      v.renderer.requestMotionVectors(true);

      const SHIFT_WGSL = \`
struct ShiftUni { offset: u32, count: u32, pad0: u32, pad1: u32, shift: vec4f };
struct SkOut { pos: vec4f, norm: vec4f, tan: vec4f };
@group(0) @binding(0) var<uniform> u_s: ShiftUni;
@group(0) @binding(1) var<storage, read_write> verts: array<SkOut>;
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u_s.count) { return; }
  let i = u_s.offset + gid.x;
  verts[i].pos = vec4f(verts[i].pos.xyz + u_s.shift.xyz, verts[i].pos.w);
}
\`;
      window.__t05ShiftX = 0.0;
      window.__t05InvShd = false;
      window.__t05Gen = 0;
      let shiftPipe = null, shiftBgl = null, shiftUni = null;
      v.addComputePass({
        id: 't05-preshadow-mutate', stage: 'preShadow', deformsShadowCasters: true,
        execute(enc, ctx) {
          const slot = ctx.preSkinOut?.slotOf?.('hero_skin') ?? ctx.getPreSkinSlot?.('hero_skin');
          const outBuf = slot?.buffer ?? ctx.preSkinOutBuf;
          if (!outBuf || slot == null) return;
          window.__t05Gen = ctx.preSkinOut?.generation ?? slot.generation ?? 0;
          if (window.__t05InvShd) {
            ctx.invalidateShadows?.();
            window.__t05InvShd = false;
          }
          const off = typeof slot === 'number' ? slot : (slot.offset ?? slot.baseVertex ?? 0);
          const cnt = typeof slot === 'number' ? 4 : (slot.vertexCount ?? slot.count ?? 4);
          const dev = ctx.device;
          if (!shiftPipe) {
            shiftBgl = dev.createBindGroupLayout({
              entries: [
                { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
              ],
            });
            shiftPipe = dev.createComputePipeline({
              layout: dev.createPipelineLayout({ bindGroupLayouts: [shiftBgl] }),
              compute: { module: dev.createShaderModule({ code: SHIFT_WGSL }), entryPoint: 'main' },
            });
            shiftUni = dev.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
          }
          const ab = new ArrayBuffer(32);
          new Uint32Array(ab, 0, 4).set([off, cnt, 0, 0]);
          new Float32Array(ab, 16, 4).set([window.__t05ShiftX, 0, 0, 0]);
          dev.queue.writeBuffer(shiftUni, 0, ab);
          const bg = dev.createBindGroup({
            layout: shiftBgl,
            entries: [
              { binding: 0, resource: { buffer: shiftUni } },
              { binding: 1, resource: { buffer: outBuf } },
            ],
          });
          const cp = enc.beginComputePass({ label: 't05-contact-shift' });
          cp.setPipeline(shiftPipe);
          cp.setBindGroup(0, bg);
          cp.dispatchWorkgroups(Math.ceil(cnt / 64), 1, 1);
          cp.end();
        },
      });

      await v.whenReady();
      for (let i = 0; i < 4; i++) await v.advance(1 / 60, { waitGpu: true });
      await waitRaf();
      const pickLeftA = (await v.pickAt(270, 180))?.objectId ?? null;
      const pickRightA = (await v.pickAt(405, 180))?.objectId ?? null;
      return { fieldInputsFound, pickLeftA, pickRightA, errs: errs.slice(), warns: warns.slice() };
    } else {
      resetLogs();
      window.__t05ShiftX = 1.65;
      window.__t05InvShd = true;
      await v.advance(1 / 60, { waitGpu: true });
      await waitRaf();
      const mvShifted = await readMvRegion(v, 385, 155, 435, 205);
      const pickLeftB = (await v.pickAt(270, 180))?.objectId ?? null;
      const pickRightB = (await v.pickAt(405, 180))?.objectId ?? null;
      return { gen: window.__t05Gen, mvShifted, pickLeftB, pickRightB, errs: errs.slice(), warns: warns.slice() };
    }
  },

  // -------------------------------------------------------------------------
  // T0-6: Lazy stencil-masked MRT Jimenez SSSS (diffuse shadow-terminator blur + sharp spec + 0 bleed into stencil==0 teeth & occluding collar!)
  // -------------------------------------------------------------------------
  async t06(enableSsss) {
    dispose(); resetLogs();
    const sc = createScene({
      preset: 'studio', sunElevation: 22, sunAzimuth: 58, sunIntensity: 4.0,
      ambientIntensity: 0.08, bloomStrength: 0, shadowStrength: 0.95, softboxes: [],
    });
    // Skin sphere on the left-center with warm albedo + glossy roughness for a crisp specular catchlight
    sc.add('skin_head', geom.sphere(1.05, 48, 32), sc.addMaterial({
      id: 'skin_mat', color: [0.92, 0.72, 0.60], roughness: 0.22, metallic: 0.0,
      sss: 0.85, ssss: Boolean(enableSsss), ssssRadius: 0.025, ssssStrength: 1.0,
    }), { pos: [-0.65, 0, 0], castShadow: true, receiveShadow: true });
    // Occluding collar sitting directly IN FRONT of the lower part of skin_head (fails depthCompare:'equal' -> MUST stay stencil==0 with 0 SSSS bleed!)
    sc.add('collar_front', geom.bevelBox(1.8, 0.45, 0.25, 0.02, 1), sc.addMaterial({
      id: 'collar_mat', color: [0.16, 0.24, 0.42], roughness: 0.55, metallic: 0.0, ssss: false,
    }), { pos: [-0.65, -0.78, 1.15], castShadow: false, receiveShadow: false });
    // Shadow blocker casting a sharp shadow terminator straight across the skin sphere
    sc.add('blocker', geom.bevelBox(0.35, 2.4, 0.35, 0.02, 1), sc.addMaterial({ color: [0.1, 0.1, 0.1], roughness: 0.9 }), {
      pos: [0.95, 0.55, 0.75], castShadow: true, receiveShadow: false,
    });
    // Adjacent stencil==0 glossy teeth/eye quad right next to skin_head (touching screen boundary!)
    sc.add('teeth_eye', geom.bevelBox(1.1, 1.8, 0.4, 0.02, 1), sc.addMaterial({
      id: 'teeth_mat', color: [0.82, 0.86, 0.92], roughness: 0.25, metallic: 0.0, ssss: false,
    }), { pos: [0.95, -0.05, 0.0], castShadow: false, receiveShadow: false });

    v = await mountViewer(vp, sc, {
      preferredBackend: 'webgpu', strictBackend: true, quality: 'high',
      msaa: 1, ssao: false, ssgi: false, shadows: true, shadowSize: 1024, continuous: false, autoFrame: false,
    });
    hook(v);
    v.setCamera({ eye: [0, 0.15, 4.4], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
    await v.whenReady();
    for (let i = 0; i < 5; i++) await v.advance(1 / 60, { waitGpu: true });
    await waitRaf();
    return { ssss: Boolean(enableSsss), stencilActive: Boolean(v.renderer._stencilActive), errs: errs.slice(), warns: warns.slice() };
  },

  // -------------------------------------------------------------------------
  // T0-7: Two 24k-vert / 100-target heads under forceBaseline: true (128 MiB storage binding cap)
  // -------------------------------------------------------------------------
  async t07() {
    dispose(); resetLogs();
    // 192 x 128 = 24,576 verts per head; 100 dense morph targets * 32 B/vert = 75 MiB/head -> 150 MiB total (> 128 MiB!)
    const makeHead = (sign) => {
      const m = makeUvSphereGrid(192, 128, 0.85);
      const vc = m.vertexCount;
      // Sparse-populated 100 targets (each target has valid Float32Array(vc * 3) so dense morphBuffer exceeds 128 MiB!)
      const zeroPos = new Float32Array(vc * 3);
      const zeroNrm = new Float32Array(vc * 3);
      const activePos = new Float32Array(vc * 3);
      for (let i = 0; i < vc; i++) activePos[i * 3 + 1] = sign * 0.12;
      const targets = new Array(100);
      for (let t = 0; t < 100; t++) {
        targets[t] = (t === 95 || t === 99)
          ? { positions: activePos, normals: zeroNrm }
          : { positions: zeroPos, normals: zeroNrm };
      }
      m.morphTargets = targets;
      return m;
    };
    const head1 = makeHead(1);
    const head2 = makeHead(-1);
    const sc = createScene({ preset: 'studio', sunIntensity: 2.2, ambientIntensity: 0.45, bloomStrength: 0, shadowStrength: 0 });
    const o1 = sc.add('head_1', head1, sc.addMaterial({ color: [0.88, 0.65, 0.55], roughness: 0.45 }), { pos: [-1.15, 0, 0] });
    const o2 = sc.add('head_2', head2, sc.addMaterial({ color: [0.55, 0.72, 0.88], roughness: 0.45 }), { pos: [1.15, 0, 0] });
    o1.skinIndex = 0;
    o2.skinIndex = 1;
    const w1 = new Float32Array(100); w1[95] = 1.0;
    const w2 = new Float32Array(100); w2[99] = 1.0;
    o1.morphWeights = w1;
    o2.morphWeights = w2;
    sc.skins = [
      { name: 'h1_sk', jointCount: 1, jointMatrices: makeIdentityMat4() },
      { name: 'h2_sk', jointCount: 1, jointMatrices: makeIdentityMat4() },
    ];

    v = await mountViewer(vp, sc, {
      preferredBackend: 'webgpu', strictBackend: true, forceBaseline: true, quality: 'high',
      msaa: 1, ssao: false, ssgi: false, shadows: false, continuous: false, autoFrame: false,
    });
    hook(v);
    v.setCamera({ eye: [0, 0, 4.6], target: [0, 0, 0], fovDeg: 45 }, { immediate: true });
    await v.renderer.setPreSkin(true);
    await v.whenReady();
    for (let i = 0; i < 4; i++) await v.advance(1 / 60, { waitGpu: true });
    await waitRaf();
    const morphBufBytes = v.renderer._world?.morphBuffer?.size ?? 0;
    const maxStorageBinding = v.renderer.device?.limits?.maxStorageBufferBindingSize ?? 0;
    return {
      vertsPerHead: head1.vertexCount,
      targetsPerHead: head1.morphTargets.length,
      morphBufBytes,
      morphBufMiB: +(morphBufBytes / 1048576).toFixed(2),
      maxStorageBinding,
      exceeds128MiB: morphBufBytes > 134217728,
      errs: errs.slice(),
      warns: warns.slice(),
    };
  },
};
window.__p0Ready = true;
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

const srv = await serve({ pages: { '/__phase0.html': PHASE0_HTML } });
let chrome = null;
try {
  chrome = await openChrome({
    width: WIDTH,
    height: HEIGHT,
    dpr: 1,
    cpu: CPU,
    uncapped: true,
    gpuLock: true,
    lockLabel: 'phase0-gpu-rtx',
  });
  await chrome.goto(srv.url + '__phase0.html', 'window.__p0Ready === true', 30000);

  if (shouldRun('T0-1')) {
    const r = await chrome.evaluate('window.__p0.t01()');
    const pass = Boolean(
      r.updOk
      && !r.mvRest.missing && !r.mvMoved.missing && !r.mvStopped.missing
      && r.mvRest.maxMag < 1e-4
      && r.mvMoved.avgAbsVx > 0.01
      && r.mvStopped.maxMag < 1e-4
      && r.errs.length === 0 && r.warns.length === 0,
    );
    record('T0-1', pass, r);
  }

  if (shouldRun('T0-2')) {
    const r = await chrome.evaluate('window.__p0.t02()');
    const th = r.twoHead;
    const pass = Boolean(
      !r.missingPreSkinHook && r.slotOk
      && r.maxOracleErr < 1e-4
      && r.gpuDelta9 > 0.00025 && r.delta9Err < 5e-5
      && !r.mvLeftStationary.missing && !r.mvRightBlink.missing
      && r.mvLeftStationary.maxMag < 1e-4
      && r.mvRightBlink.avgMag > 0.01
      && th && th.mvHeadABlink.avgMag > 0.01 && th.mvHeadBStill.maxMag < 1e-4
      && th.mvHeadAStill.maxMag < 1e-4 && th.mvHeadBBlink.avgMag > 0.01
      && r.errs.length === 0 && r.warns.length === 0,
    );
    record('T0-2', pass, r);
  }

  if (shouldRun('T0-3')) {
    const rOff = await chrome.evaluate("window.__p0.t03('off')");
    const pOff = Buffer.from(await chrome.screenshot(), 'base64');
    const rOn = await chrome.evaluate("window.__p0.t03('on')");
    const pOn = Buffer.from(await chrome.screenshot(), 'base64');
    const quadStats = regionStats(pOn, 230, 90, 410, 270);
    const diff = diffRegion(pOff, pOn, 230, 90, 410, 270, 2);
    const errs = [...rOff.errs, ...rOn.errs];
    const warns = [...rOff.warns, ...rOn.warns];
    const pass = Boolean(
      quadStats.luma > 40
      && diff.meanAbs < 2.0 && diff.maxCh <= 4
      && errs.length === 0 && warns.length === 0,
    );
    record('T0-3', pass, { quadStats, diff, errs, warns });
  }

  if (shouldRun('T0-4')) {
    const r = await chrome.evaluate('window.__p0.t04()');
    const pass = Boolean(
      r.computeDispatchesInFrame === 2
      && r.dispatchedVerts === r.expectedVerts
      && !r.mvChar2AfterHide.missing && !r.mvChar1AfterShow.missing && !r.mvChar2AfterShow.missing
      && r.mvChar2AfterHide.maxMag < 1e-4
      && r.mvChar1AfterShow.maxMag < 1e-4
      && r.mvChar2AfterShow.maxMag < 1e-4
      && r.errs.length === 0 && r.warns.length === 0,
    );
    record('T0-4', pass, r);
  }

  if (shouldRun('T0-5')) {
    const rA = await chrome.evaluate("window.__p0.t05('A')");
    const pA = Buffer.from(await chrome.screenshot(), 'base64');
    const rB = await chrome.evaluate("window.__p0.t05('B')");
    const pB = Buffer.from(await chrome.screenshot(), 'base64');
    const mainDiff = diffRegion(pA, pB, 200, 100, 480, 260, 8);
    // Wall shadow sits below/behind the hero quad
    const shadowDiff = diffRegion(pA, pB, 140, 235, 500, 330, 6);
    const errs = [...rA.errs, ...rB.errs];
    const warns = [...rA.warns, ...rB.warns];
    const pass = Boolean(
      rA.fieldInputsFound?.hasTangent && rA.fieldInputsFound?.hasUv1 && rA.fieldInputsFound?.hasLocalPos
      && rB.gen >= 1
      && rA.pickLeftA === 'hero_skin' && rA.pickRightA === 'shadow_wall'
      && rB.pickLeftB === 'shadow_wall' && rB.pickRightB === 'hero_skin'
      && mainDiff.changed > 2000 && shadowDiff.changed > 200
      && !rB.mvShifted.missing && rB.mvShifted.avgAbsVx > 0.01
      && errs.length === 0 && warns.length === 0,
    );
    record('T0-5', pass, {
      fieldInputsFound: rA.fieldInputsFound, gen: rB.gen,
      pickLeft: [rA.pickLeftA, rB.pickLeftB],
      pickRight: [rA.pickRightA, rB.pickRightB],
      mainDiff, shadowDiff, mvShifted: rB.mvShifted, errs, warns,
    });
  }

  if (shouldRun('T0-6')) {
    const rOff = await chrome.evaluate('window.__p0.t06(false)');
    const pOff = Buffer.from(await chrome.screenshot(), 'base64');
    const rOn = await chrome.evaluate('window.__p0.t06(true)');
    const pOn = Buffer.from(await chrome.screenshot(), 'base64');
    // Skin sphere upper-center (~x 180..345, y 85..215); occluding collar strictly inside (~x 200..305, y 274..312); teeth_eye (~x 415..475, y 105..255)
    const skinDiff = diffRegion(pOff, pOn, 180, 85, 345, 215, 3);
    const skinOffStats = regionStats(pOff, 180, 85, 345, 215);
    const skinOnStats = regionStats(pOn, 180, 85, 345, 215);
    const collarDiff = diffRegion(pOff, pOn, 200, 274, 305, 312, 2);
    const collarStats = regionStats(pOn, 200, 274, 305, 312);
    const teethDiff = diffRegion(pOff, pOn, 415, 105, 475, 255, 2);
    const errs = [...rOff.errs, ...rOn.errs];
    const warns = [...rOff.warns, ...rOn.warns];
    const pass = Boolean(
      rOn.stencilActive
      && skinDiff.changed > 100
      && skinOnStats.maxLuma >= skinOffStats.maxLuma * 0.85
      && collarStats.b > collarStats.r
      && collarDiff.maxCh <= 1
      && teethDiff.maxCh <= 1
      && errs.length === 0 && warns.length === 0,
    );
    record('T0-6', pass, {
      stencilActive: rOn.stencilActive,
      skinDiff, skinOffMaxLuma: skinOffStats.maxLuma, skinOnMaxLuma: skinOnStats.maxLuma,
      collarStats, collarDiff, teethDiff, errs, warns,
    });
  }

  if (shouldRun('T0-7')) {
    const r = await chrome.evaluate('window.__p0.t07()');
    const p = Buffer.from(await chrome.screenshot(), 'base64');
    const h1Stats = regionStats(p, 160, 110, 270, 250);
    const h2Stats = regionStats(p, 370, 110, 480, 250);
    const pass = Boolean(
      r.exceeds128MiB
      && h1Stats.luma > 35 && h2Stats.luma > 35
      && r.errs.length === 0 && r.warns.length === 0,
    );
    record('T0-7', pass, { ...r, h1Stats, h2Stats });
  }

  const cdpLogs = chrome.logs.slice();
  record('CDP-LOGS', cdpLogs.length === 0, { logs: cdpLogs });
} finally {
  if (chrome) await chrome.close();
  await srv.close();
}

console.log(`PHASE0_RTX_ALL_PASS=${allPass} (${summary.filter((s) => s.pass).length}/${summary.length})`);
if (!allPass) process.exit(1);
