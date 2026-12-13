// @gelatin/engine/gpu/hdri — Radiance HDR (.hdr) RGBE Codec & Baseline WebGPU 1.0 PMREM/Irradiance Baker

import { ANYTHING, numberFrom, readOptions } from '../core/names.mjs';

const TWO_PI = Math.PI * 2;
const MAX_HDR = 65000;
const EXP_LUT = new Float64Array(256);
for (let e = 1; e < 256; e++) EXP_LUT[e] = 2 ** (e - 136);
const PIPES = new WeakMap();

const HEAD_WGSL = `struct HdriParams{dstW:u32,dstH:u32,p2:f32,p3:u32};
@group(0)@binding(0)var<uniform>u_hp:HdriParams;@group(0)@binding(1)var srcTex:texture_2d<f32>;@group(0)@binding(2)var linSamp:sampler;@group(0)@binding(3)var dstTex:texture_storage_2d<rgba16float,write>;
fn eqCl(c:vec3f)->vec3f{return clamp(c,vec3f(0.0),vec3f(65000.0));}
fn eqSmp(uv:vec2f)->vec3f{return eqCl(textureSampleLevel(srcTex,linSamp,uv,0.0).rgb);}
fn eqPx(g:vec2u)->vec2f{return(vec2f(g)+0.5)/vec2f(f32(u_hp.dstW),f32(u_hp.dstH));}`;

const EQ_WGSL = `const PI:f32=3.14159265359;const TWO_PI:f32=6.28318530718;
fn eqDir(uv:vec2f)->vec3f{let phi=(uv.x-0.5)*TWO_PI;let th=uv.y*PI;let st=sin(th);return vec3f(st*cos(phi),cos(th),st*sin(phi));}
fn eqUv(d:vec3f)->vec2f{let az=select(atan2(d.z,d.x),0.0,abs(d.x)+abs(d.z)<1e-7);return vec2f(fract(az/TWO_PI+0.5),acos(clamp(d.y,-1.0,1.0))/PI);}
fn hms(i:u32,n:u32)->vec2f{return vec2f(f32(i)/f32(n),f32(reverseBits(i))*2.3283064365386963e-10);}
fn eqOnb(nv:vec3f)->mat3x3f{let up=select(vec3f(0.0,1.0,0.0),vec3f(1.0,0.0,0.0),abs(nv.y)>0.999);let tx=normalize(cross(up,nv));return mat3x3f(tx,cross(nv,tx),nv);}`;

export const HDRI_BLIT_WGSL = `${HEAD_WGSL}
@compute @workgroup_size(8,8,1)fn cs_hdri_blit(@builtin(global_invocation_id)gid:vec3u){if(gid.x>=u_hp.dstW||gid.y>=u_hp.dstH){return;}textureStore(dstTex,vec2i(gid.xy),vec4f(eqSmp(eqPx(gid.xy)),1.0));}`;

export const HDRI_GGX_PREFILTER_WGSL = `${HEAD_WGSL}
${EQ_WGSL}
fn importanceSampleGGX(xi:vec2f,onb:mat3x3f,rg:f32)->vec3f{let a=rg*rg;let a2=a*a;let phi=TWO_PI*xi.x;let ct=sqrt(clamp((1.0-xi.y)/(1.0+(a2-1.0)*xi.y),0.0,1.0));let st=sqrt(max(1.0-ct*ct,0.0));return normalize(onb*vec3f(cos(phi)*st,sin(phi)*st,ct));}
@compute @workgroup_size(8,8,1)fn cs_hdri_prefilter(@builtin(global_invocation_id)gid:vec3u){if(gid.x>=u_hp.dstW||gid.y>=u_hp.dstH){return;}
let nv=eqDir(eqPx(gid.xy));let onb=eqOnb(nv);let rg=clamp(u_hp.p2,0.02,1.0);let cnt=max(u_hp.p3,1u);var acc=vec3f(0.0);var wSum=0.0;
for(var i=0u;i<cnt;i++){let hv=importanceSampleGGX(hms(i,cnt),onb,rg);let lv=normalize(2.0*dot(nv,hv)*hv-nv);let ndl=max(dot(nv,lv),0.0);if(ndl>0.0){acc+=eqSmp(eqUv(lv))*ndl;wSum+=ndl;}}
textureStore(dstTex,vec2i(gid.xy),vec4f(eqCl(select(vec3f(0.0),acc/max(wSum,1e-5),wSum>1e-5)),1.0));}`;

export const HDRI_IRRADIANCE_WGSL = `${HEAD_WGSL}
${EQ_WGSL}
@compute @workgroup_size(8,8,1)fn cs_hdri_irradiance(@builtin(global_invocation_id)gid:vec3u){if(gid.x>=u_hp.dstW||gid.y>=u_hp.dstH){return;}
let onb=eqOnb(eqDir(eqPx(gid.xy)));let cnt=max(u_hp.p3,1u);var acc=vec3f(0.0);
for(var i=0u;i<cnt;i++){let xi=hms(i,cnt);let phi=TWO_PI*xi.x;let st=sqrt(clamp(xi.y,0.0,1.0));let ct=sqrt(max(1.0-xi.y,0.0));acc+=eqSmp(eqUv(normalize(onb*vec3f(cos(phi)*st,sin(phi)*st,ct))));}
textureStore(dstTex,vec2i(gid.xy),vec4f(eqCl(acc/f32(cnt)),1.0));}`;

const DEC = new TextDecoder();
const toU8 = (v) => v instanceof Uint8Array ? v : v instanceof ArrayBuffer ? new Uint8Array(v) : ArrayBuffer.isView(v) ? new Uint8Array(v.buffer, v.byteOffset, v.byteLength) : null;
const clampHdr = (v) => v > MAX_HDR ? MAX_HDR : (v > 0 ? v : 0);
const fail = (m) => { throw new Error(`HDR: ${m}`); };

export function isHDR(bytes) {
  const u8 = toU8(bytes);
  if (!u8 || u8.length < 6 || u8[0] !== 35 || u8[1] !== 63) return false;
  const s = DEC.decode(u8.subarray(0, Math.min(10, u8.length)));
  return s.startsWith('#?RADIANCE') || s.startsWith('#?RGBE');
}

export function parseHDR(input) {
  const u8 = toU8(input);
  if (!isHDR(u8)) fail('magic');

  const len = u8.length;
  let pos = 0, exposure = 1, gamma = 1, blank = false, line;
  const nextLine = () => {
    if (pos >= len) return null;
    let e = u8.indexOf(10, pos);
    const next = e < 0 ? len : e + 1;
    if (e < 0) e = len;
    if (e > pos && u8[e - 1] === 13) e--;
    const s = DEC.decode(u8.subarray(pos, e));
    pos = next;
    return s.trim();
  };

  while ((line = nextLine()) !== null) {
    if (!line) { blank = true; break; }
    const eq = line[0] === '#' ? -1 : line.indexOf('=');
    if (eq < 0) continue;
    const k = line.slice(0, eq).trim().toUpperCase(), v = line.slice(eq + 1).trim(), n = +v;
    if (k === 'FORMAT' && v.toLowerCase() !== '32-bit_rle_rgbe') fail(`format ${v}`);
    if (k === 'EXPOSURE' && n > 0 && Number.isFinite(n)) exposure *= n;
    if (k === 'GAMMA' && n > 0 && Number.isFinite(n)) gamma = n;
  }
  if (!blank) fail('header');

  let resLine = '';
  while (!resLine && (line = nextLine()) !== null) resLine = line;
  const m = /^([+-])([XY])\s+(\d+)\s+([+-])([XY])\s+(\d+)$/.exec(resLine);
  if (!m || m[2] === m[5]) fail('size');
  const swapped = m[2] === 'X';
  const width = +(swapped ? m[3] : m[6]), height = +(swapped ? m[6] : m[3]);
  const flipX = (swapped ? m[1] : m[4]) === '-', flipY = (swapped ? m[4] : m[1]) === '+';
  if (!(width > 0 && height > 0) || width > 32768 || height > 32768) fail('size');

  const scanCount = swapped ? width : height, scanLen = swapped ? height : width;
  const ch = [0, 1, 2, 3].map(() => new Uint8Array(scanLen));
  const data = new Float32Array(width * height * 4);

  for (let sc = 0; sc < scanCount; sc++) {
    if (pos + 4 > len) fail('EOF');
    const b0 = u8[pos], b1 = u8[pos + 1], b2 = u8[pos + 2], b3 = u8[pos + 3];
    if (scanLen <= 0x7fff && b0 === 2 && b1 === 2 && !(b2 & 0x80)) {
      if (((b2 << 8) | b3) !== scanLen) fail('RLE');
      pos += 4;
      for (const dst of ch) {
        for (let x = 0; x < scanLen;) {
          if (pos >= len) fail('EOF');
          const cnt = u8[pos++];
          if (cnt > 128) {
            const run = cnt - 128;
            if (pos >= len || x + run > scanLen) fail('RLE');
            dst.fill(u8[pos++], x, x + run);
            x += run;
          } else {
            if (!cnt || pos + cnt > len || x + cnt > scanLen) fail('RLE');
            dst.set(u8.subarray(pos, pos + cnt), x);
            pos += cnt; x += cnt;
          }
        }
      }
    } else {
      for (let x = 0, rs = 0; x < scanLen;) {
        if (pos + 4 > len) fail('EOF');
        const rv = u8[pos++], gv = u8[pos++], bv = u8[pos++], ev = u8[pos++];
        if (rv === 1 && gv === 1 && bv === 1) {
          const run = ev << rs;
          if (!x || x + run > scanLen) fail('RLE');
          for (const dst of ch) dst.fill(dst[x - 1], x, x + run);
          x += run; rs += 8;
        } else {
          ch[0][x] = rv; ch[1][x] = gv; ch[2][x] = bv; ch[3][x] = ev;
          x++; rs = 0;
        }
      }
    }

    for (let i = 0; i < scanLen; i++) {
      const sx = swapped ? sc : i, sy = swapped ? i : sc;
      const o = ((flipY ? height - 1 - sy : sy) * width + (flipX ? width - 1 - sx : sx)) * 4;
      const e = ch[3][i];
      if (!e) data[o] = data[o + 1] = data[o + 2] = 0;
      else {
        const s = EXP_LUT[e];
        for (let c = 0; c < 3; c++) data[o + c] = clampHdr((ch[c][i] + 0.5) * s);
      }
      data[o + 3] = 1;
    }
  }
  return { width, height, data, exposure, gamma };
}

export function encodeHDR(width, height, rgbaFloat32) {
  const w = width | 0, h = height | 0, count = w * h;
  if (w <= 0 || h <= 0 || !rgbaFloat32 || rgbaFloat32.length < count * 4) fail('encode');
  const hdr = `#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y ${h} +X ${w}\n`;
  const out = new Uint8Array(hdr.length + count * 4);
  for (let i = 0; i < hdr.length; i++) out[i] = hdr.charCodeAt(i);
  const posF = (x) => (Number.isFinite(x) && x > 0 ? x : 0);

  for (let i = 0, o = hdr.length; i < count; i++, o += 4) {
    const p = i * 4, rc = posF(rgbaFloat32[p]), gc = posF(rgbaFloat32[p + 1]), bc = posF(rgbaFloat32[p + 2]);
    const v = Math.max(rc, gc, bc);
    if (v < 1e-32) continue;
    let e = Math.floor(Math.log2(v)) + 1, sc = 2 ** -e;
    if (v * sc >= 1) { e++; sc *= 0.5; } else if (v * sc < 0.5) { e--; sc *= 2; }
    let eb = e + 128;
    if (eb <= 0) continue;
    if (eb > 255) { eb = 255; sc = 2 ** -127; }
    const s = sc * 256;
    out[o] = Math.min(255, Math.floor(rc * s));
    out[o + 1] = Math.min(255, Math.floor(gc * s));
    out[o + 2] = Math.min(255, Math.floor(bc * s));
    out[o + 3] = eb;
  }
  return out;
}

const norm3 = (x, y, z) => { const l = Math.hypot(x, y, z) || 1; return [x / l, y / l, z / l]; };
const sstep = (a, b, x) => { const t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

const STUDIO = /* @__PURE__ */ (() => Object.fromEntries(['exposure', 'keyIntensity', 'fillIntensity', 'rimIntensity', 'sunIntensity'].map((k) => [k, numberFrom(0)])))();

export function createProceduralStudioHDRI(width = 256, height = 128, settings = {}) {
  readOptions({ width, height }, { width: numberFrom(8), height: numberFrom(4) }, 'createProceduralStudioHDRI(width, height, settings)');
  const opts = readOptions(settings, STUDIO, 'createProceduralStudioHDRI settings');
  const w = Math.max(8, width | 0), h = Math.max(4, height | 0), exp = opts.exposure ?? 1;
  const panels = [
    [[0.68, 0.52, 0.52], [1, 0.84, 0.62], (opts.keyIntensity ?? 15) * exp, 0.36, 0.24],
    [[-0.78, 0.34, -0.52], [0.38, 0.78, 1], (opts.fillIntensity ?? 6.5) * exp, 0.52, 0.34],
    [[-0.18, 0.78, 0.6], [0.92, 0.96, 1], (opts.rimIntensity ?? 9.5) * exp, 0.42, 0.14],
  ].map(([dir, col, intensity, hw, hh]) => {
    const d = norm3(...dir), a = Math.abs(d[1]) > 0.95 ? 1 : 0, b = 1 - a;
    const tx = norm3(b * d[2], -a * d[2], a * d[1] - b * d[0]);
    const ty = [d[1] * tx[2] - d[2] * tx[1], d[2] * tx[0] - d[0] * tx[2], d[0] * tx[1] - d[1] * tx[0]];
    return { d, tx, ty, col, intensity, hw, hh };
  });
  const keyD = panels[0].d, sunInt = (opts.sunIntensity ?? 8) * exp;
  const data = new Float32Array(w * h * 4);
  const bg = [[0.14, 0.035, 0.015, 0.06], [0.155, 0.045, 0.017, 0.07], [0.19, 0.075, 0.024, 0.095]];

  for (let y = 0; y < h; y++) {
    const th = ((y + 0.5) / h) * Math.PI, st = Math.sin(th), ct = Math.cos(th);
    const up = Math.max(ct, 0) ** 0.55, fl = sstep(0.04, -0.45, ct), bd = Math.max(1 - Math.abs(ct - 0.05) * 2.4, 0) ** 3;
    const b0 = ((bg[0][0] * (1 - up) + bg[0][1] * up) * (1 - fl) + bg[0][2] * fl + bg[0][3] * bd) * exp;
    const b1 = ((bg[1][0] * (1 - up) + bg[1][1] * up) * (1 - fl) + bg[1][2] * fl + bg[1][3] * bd) * exp;
    const b2 = ((bg[2][0] * (1 - up) + bg[2][1] * up) * (1 - fl) + bg[2][2] * fl + bg[2][3] * bd) * exp;

    for (let x = 0; x < w; x++) {
      const phi = ((x + 0.5) / w - 0.5) * TWO_PI, dx = st * Math.cos(phi), dz = st * Math.sin(phi);
      let r = b0, g = b1, b = b2;
      for (const pn of panels) {
        const ca = dx * pn.d[0] + ct * pn.d[1] + dz * pn.d[2];
        if (ca > 0.08) {
          const rx = dx / ca - pn.d[0], ry = ct / ca - pn.d[1], rz = dz / ca - pn.d[2];
          const px = rx * pn.tx[0] + ry * pn.tx[1] + rz * pn.tx[2], py = rx * pn.ty[0] + ry * pn.ty[1] + rz * pn.ty[2];
          const mk = sstep(0.06, -0.02, Math.max(Math.abs(px) - pn.hw, Math.abs(py) - pn.hh));
          if (mk > 0) {
            const s = pn.intensity * mk * (1 - 0.22 * Math.min(1, Math.hypot(px / pn.hw, py / pn.hh)));
            r += pn.col[0] * s; g += pn.col[1] * s; b += pn.col[2] * s;
          }
        }
      }
      const kd = dx * keyD[0] + ct * keyD[1] + dz * keyD[2];
      if (kd > 0.7) { const c = (kd ** 96) * sunInt; r += c; g += c * 0.9; b += c * 0.74; }
      const o = (y * w + x) * 4;
      data[o] = clampHdr(r); data[o + 1] = clampHdr(g); data[o + 2] = clampHdr(b); data[o + 3] = 1;
    }
  }
  return { width: w, height: h, data };
}

export function float32ToFloat16Array(f32) {
  const len = f32.length, out = new Uint16Array(len);
  const u32 = f32 instanceof Float32Array && !(f32.byteOffset & 3)
    ? new Uint32Array(f32.buffer, f32.byteOffset, len)
    : new Uint32Array(Float32Array.from(f32).buffer);
  for (let i = 0; i < len; i++) {
    const x = u32[i], s = (x >>> 16) & 0x8000, exp = (x >>> 23) & 0xff, mant = x & 0x7fffff;
    if (exp === 0xff) { out[i] = mant ? 0 : (s | 0x7bff); continue; }
    const e = exp - 112;
    if (e >= 31) out[i] = s | 0x7bff;
    else if (e < -10) out[i] = s;
    else {
      const sub = e <= 0, m = sub ? (mant | 0x800000) : mant, sh = sub ? 14 - e : 13;
      const half = 1 << (sh - 1), lo = m & ((1 << sh) - 1);
      let q = (m >>> sh) + (sub ? 0 : (e << 10));
      if (lo > half || (lo === half && (q & 1))) q++;
      out[i] = s | (q > 0x7bff ? 0x7bff : q);
    }
  }
  return out;
}

const v2d = (t, b = 0, c = 1) => t.createView({ dimension: '2d', baseMipLevel: b, mipLevelCount: c });
const mkTex = (d, w, h, m, usage) => d.createTexture({ size: [w, h, 1], mipLevelCount: m, format: 'rgba16float', usage });
const eqSamp = (d) => d.createSampler({ addressModeU: 'repeat', addressModeV: 'clamp-to-edge', magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear' });
const kill = (...xs) => { for (const x of xs) try { x?.destroy(); } catch { /* already gone with its device */ } };

export function createDefaultHdriFallback(device) {
  const blk = new Uint16Array([0, 0, 0, 0x3c00]);
  const mk1 = () => { const t = mkTex(device, 1, 1, 1, 6); device.queue.writeTexture({ texture: t }, blk, { bytesPerRow: 8, rowsPerImage: 1 }, [1, 1, 1]); return t; };
  const envTex = mk1(), irrTex = mk1();
  const envView = v2d(envTex);
  return {
    envTex, envView, bgView: envView, irrTex, irrView: v2d(irrTex), sampler: eqSamp(device),
    width: 1, height: 1, mipCount: 1, isActive: false,
    destroy() { kill(envTex, irrTex); },
  };
}

function getHdriPipelines(device) {
  let cached = PIPES.get(device);
  if (cached) return cached;
  const bgl = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: 4, buffer: { type: 'uniform' } },
      { binding: 1, visibility: 4, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 2, visibility: 4, sampler: { type: 'filtering' } },
      { binding: 3, visibility: 4, storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' } },
    ],
  });
  const layout = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
  const mkP = (code, entryPoint) => device.createComputePipelineAsync({ layout, compute: { module: device.createShaderModule({ code }), entryPoint } });
  cached = Promise.all([
    mkP(HDRI_BLIT_WGSL, 'cs_hdri_blit'),
    mkP(HDRI_GGX_PREFILTER_WGSL, 'cs_hdri_prefilter'),
    mkP(HDRI_IRRADIANCE_WGSL, 'cs_hdri_irradiance'),
  ]).then(([blitPipe, prefilterPipe, irrPipe]) => ({ bgl, blitPipe, prefilterPipe, irrPipe }))
    .catch((e) => { PIPES.delete(device); throw e; });
  PIPES.set(device, cached);
  return cached;
}

const BAKE = /* @__PURE__ */ (() => ({ size: ANYTHING, mipCount: numberFrom(1), samples: numberFrom(8), irradianceSamples: numberFrom(16), keepBg: ANYTHING }))();

export async function createHdriEnvironment(device, source, settings = {}) {
  const opts = readOptions(settings, BAKE, 'setHDRI');
  const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now()), t0 = now();
  let parsed;
  if (typeof source === 'string') {
    const resp = await fetch(source);
    if (!resp.ok) fail(`fetch ${resp.status}`);
    parsed = parseHDR(await resp.arrayBuffer());
  } else if (source instanceof ArrayBuffer || ArrayBuffer.isView(source)) parsed = parseHDR(source);
  else if (source?.width > 0 && source?.height > 0 && source?.data) parsed = source;
  else throw new TypeError('Unsupported HDRI source');

  const srcW = parsed.width | 0, srcH = parsed.height | 0, need = srcW * srcH * 4;
  if (parsed.data.length < need) fail('pixels');
  const trimmed = parsed.data.length === need ? parsed.data : (parsed.data.subarray ? parsed.data.subarray(0, need) : parsed.data.slice(0, need));
  const u16 = parsed.data instanceof Uint16Array ? trimmed : float32ToFloat16Array(trimmed);

  const pipes = await getHdriPipelines(device);
  const sz = opts.size;
  let p2 = 1; while (p2 < srcW && p2 < 4096) p2 <<= 1;
  const envW = Math.max(32, (Array.isArray(sz) ? sz[0] : sz > 0 ? sz : Math.max(256, Math.min(512, p2))) | 0);
  const envH = Math.max(16, (Array.isArray(sz) ? sz[1] : sz > 0 ? envW >> 1 : Math.max(128, envW >> 1)) | 0);
  const mipCount = Math.max(1, Math.min(opts.mipCount ?? 6, Math.floor(Math.log2(Math.max(envW, envH))) + 1));
  const irrW = 64, irrH = 32, ggxS = Math.max(8, (opts.samples ?? 64) | 0), irrS = Math.max(16, (opts.irradianceSamples ?? 128) | 0);

  const srcTex = mkTex(device, srcW, srcH, 1, 6);
  device.queue.writeTexture({ texture: srcTex }, u16, { bytesPerRow: srcW * 8, rowsPerImage: srcH }, [srcW, srcH, 1]);
  const srcView = v2d(srcTex);
  const envTex = mkTex(device, envW, envH, mipCount, 14);
  const irrTex = mkTex(device, irrW, irrH, 1, 12);
  const sampler = eqSamp(device);

  const uniData = new ArrayBuffer((mipCount + 1) * 256);
  const setSlot = (s, w, h, f2, u3) => {
    const u32 = new Uint32Array(uniData, s * 256, 4);
    u32[0] = w; u32[1] = h; new Float32Array(uniData, s * 256 + 8, 1)[0] = f2; u32[3] = u3;
  };
  setSlot(0, envW, envH, 0, 0);
  for (let m = 1; m < mipCount; m++) setSlot(m, Math.max(1, envW >> m), Math.max(1, envH >> m), m / (mipCount - 1), ggxS);
  setSlot(mipCount, irrW, irrH, 0, irrS);

  const uniBuf = device.createBuffer({ size: uniData.byteLength, usage: 72 });
  device.queue.writeBuffer(uniBuf, 0, uniData);

  const enc = device.createCommandEncoder();
  const run = (pipe, jobs) => {
    const pass = enc.beginComputePass();
    pass.setPipeline(pipe);
    for (const [slot, dstV, w, h] of jobs) {
      pass.setBindGroup(0, device.createBindGroup({
        layout: pipes.bgl,
        entries: [
          { binding: 0, resource: { buffer: uniBuf, offset: slot * 256, size: 16 } },
          { binding: 1, resource: srcView },
          { binding: 2, resource: sampler },
          { binding: 3, resource: dstV },
        ],
      }));
      pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8), 1);
    }
    pass.end();
  };

  run(pipes.blitPipe, [[0, v2d(envTex, 0), envW, envH]]);
  if (mipCount > 1) {
    const mips = [];
    for (let m = 1; m < mipCount; m++) mips.push([m, v2d(envTex, m), Math.max(1, envW >> m), Math.max(1, envH >> m)]);
    run(pipes.prefilterPipe, mips);
  }
  run(pipes.irrPipe, [[mipCount, v2d(irrTex, 0), irrW, irrH]]);

  const keepBg = Boolean(opts.keepBg) && srcW > envW;
  device.queue.submit([enc.finish()]);
  const bakeTimeMs = now() - t0;
  device.queue.onSubmittedWorkDone?.().then(() => (keepBg ? kill(uniBuf) : kill(srcTex, uniBuf)));

  const envView = v2d(envTex, 0, mipCount);
  return {
    envTex, envView, bgTex: keepBg ? srcTex : null, bgView: keepBg ? srcView : envView,
    irrTex, irrView: v2d(irrTex), sampler,
    width: envW, height: envH, bgWidth: keepBg ? srcW : envW, bgHeight: keepBg ? srcH : envH,
    mipCount, isActive: true, bakeTimeMs,
    destroy() { kill(envTex, irrTex, keepBg ? srcTex : null); },
  };
}
