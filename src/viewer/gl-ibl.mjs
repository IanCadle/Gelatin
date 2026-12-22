// @gelatin/engine/viewer/gl-ibl — Lazy WebGL 2 HDRI loader, L2 spherical-harmonics irradiance projector, and mip prefilter.
// Loaded via dynamic import('./gl-ibl.mjs') only when setHDRI() is called so the base WebGL 2 bundle stays minimal.
import { downsampleEquirectSolidAngle, extractSunFromEquirect, float32ToFloat16Array, parseHDR } from '../gpu/hdri.mjs';

const PI = Math.PI;
const TWO_PI = PI * 2;
const SH_BASIS = [0.282095, 0.488603, 0.488603, 0.488603, 1.092548, 1.092548, 0.315392, 1.092548, 0.546274];
// Cosine-lobe convolution weights divided by PI (Ramamoorthi & Hanrahan 2001): A_0/PI=1, A_1/PI=2/3, A_2/PI=1/4.
const SH_CONV = [1, 2 / 3, 2 / 3, 2 / 3, 0.25, 0.25, 0.25, 0.25, 0.25];

/** Project an equirectangular RGBA Float32 radiance image into 9 pre-convolved L2 SH irradiance vec4s (36 floats). */
export function projectEquirectSH(width, height, data) {
  const sh = new Float32Array(36);
  const shrunk = downsampleEquirectSolidAngle(width, height, data, 256, 128);
  const srcW = shrunk.width, srcH = shrunk.height, px = shrunk.data;
  const sw = Math.max(srcW, 64), shH = Math.max(srcH, 32);
  const dPhi = TWO_PI / sw;
  const b = new Float64Array(9);
  const acc = new Float64Array(27);
  let wTotal = 0;

  for (let y = 0; y < shH; y++) {
    const sy = srcH === shH ? y : Math.min(srcH - 1, Math.floor(((y + 0.5) / shH) * srcH));
    const th0 = (y / shH) * PI, th1 = ((y + 1) / shH) * PI, th = 0.5 * (th0 + th1);
    const st = Math.sin(th), ct = Math.cos(th);
    const dOmega = (Math.cos(th0) - Math.cos(th1)) * dPhi;
    wTotal += dOmega * sw;
    const row = sy * srcW;
    for (let x = 0; x < sw; x++) {
      const sx = srcW === sw ? x : Math.min(srcW - 1, Math.floor(((x + 0.5) / sw) * srcW));
      const phi = ((x + 0.5) / sw - 0.5) * TWO_PI;
      const dx = st * Math.cos(phi), dy = ct, dz = st * Math.sin(phi);
      const o = (row + sx) * 4;
      const r = px[o] > 0 && Number.isFinite(px[o]) ? px[o] : 0;
      const g = px[o + 1] > 0 && Number.isFinite(px[o + 1]) ? px[o + 1] : 0;
      const bl = px[o + 2] > 0 && Number.isFinite(px[o + 2]) ? px[o + 2] : 0;
      b[0] = SH_BASIS[0];
      b[1] = SH_BASIS[1] * dy;
      b[2] = SH_BASIS[2] * dz;
      b[3] = SH_BASIS[3] * dx;
      b[4] = SH_BASIS[4] * dx * dy;
      b[5] = SH_BASIS[5] * dy * dz;
      b[6] = SH_BASIS[6] * (3 * dz * dz - 1);
      b[7] = SH_BASIS[7] * dx * dz;
      b[8] = SH_BASIS[8] * (dx * dx - dy * dy);
      for (let k = 0; k < 9; k++) {
        const w = b[k] * dOmega;
        acc[k * 3] += r * w;
        acc[k * 3 + 1] += g * w;
        acc[k * 3 + 2] += bl * w;
      }
    }
  }
  const norm = wTotal > 0 ? (4 * PI) / wTotal : 1;
  for (let k = 0; k < 9; k++) {
    const s = norm * SH_CONV[k] * SH_BASIS[k];
    sh[k * 4] = acc[k * 3] * s;
    sh[k * 4 + 1] = acc[k * 3 + 1] * s;
    sh[k * 4 + 2] = acc[k * 3 + 2] * s;
    sh[k * 4 + 3] = 0;
  }
  return sh;
}

/** Downsample an RGBA Float32 equirectangular image into (dstW x dstH), using solid-angle area integration when shrinking. */
function resampleEquirect(src, sw, sh, dw, dh) {
  if (sw === dw && sh === dh) return src;
  if (dw <= sw && dh <= sh) return downsampleEquirectSolidAngle(sw, sh, src, dw, dh).data;
  const out = new Float32Array(dw * dh * 4);
  for (let y = 0; y < dh; y++) {
    const fy = ((y + 0.5) / dh) * sh - 0.5;
    const y0 = Math.max(0, Math.min(sh - 1, Math.floor(fy)));
    const y1 = Math.max(0, Math.min(sh - 1, y0 + 1));
    const ty = Math.max(0, Math.min(1, fy - y0));
    for (let x = 0; x < dw; x++) {
      const fx = ((x + 0.5) / dw) * sw - 0.5;
      const x0 = ((Math.floor(fx) % sw) + sw) % sw;
      const x1 = (x0 + 1) % sw;
      const tx = fx - Math.floor(fx);
      const o00 = (y0 * sw + x0) * 4, o10 = (y0 * sw + x1) * 4, o01 = (y1 * sw + x0) * 4, o11 = (y1 * sw + x1) * 4;
      const dst = (y * dw + x) * 4;
      const w00 = (1 - tx) * (1 - ty), w10 = tx * (1 - ty), w01 = (1 - tx) * ty, w11 = tx * ty;
      for (let c = 0; c < 3; c++) out[dst + c] = src[o00 + c] * w00 + src[o10 + c] * w10 + src[o01 + c] * w01 + src[o11 + c] * w11;
      out[dst + 3] = 1;
    }
  }
  return out;
}

/** 3x3 separable wrap-X / clamp-Y Gaussian-like blur to prefilter roughness mip levels smoothly. */
function blurEquirect(src, w, h) {
  const tmp = new Float32Array(w * h * 4), out = new Float32Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const xm = (x + w - 1) % w, xp = (x + 1) % w;
      const o0 = (row + xm) * 4, o1 = (row + x) * 4, o2 = (row + xp) * 4;
      for (let c = 0; c < 3; c++) tmp[o1 + c] = src[o0 + c] * 0.25 + src[o1 + c] * 0.5 + src[o2 + c] * 0.25;
      tmp[o1 + 3] = 1;
    }
  }
  for (let y = 0; y < h; y++) {
    const ym = Math.max(0, y - 1) * w, y0 = y * w, yp = Math.min(h - 1, y + 1) * w;
    for (let x = 0; x < w; x++) {
      const o0 = (ym + x) * 4, o1 = (y0 + x) * 4, o2 = (yp + x) * 4;
      for (let c = 0; c < 3; c++) out[o1 + c] = tmp[o0 + c] * 0.25 + tmp[o1 + c] * 0.5 + tmp[o2 + c] * 0.25;
      out[o1 + 3] = 1;
    }
  }
  return out;
}

/** Encode RGBA Float32 HDR pixels into 8-bit RGBE for fallback devices without RGBA16F upload. */
function float32ToRgbe8(f32) {
  const count = f32.length >> 2, out = new Uint8Array(count * 4);
  for (let i = 0; i < count; i++) {
    const p = i * 4, r = f32[p] > 0 ? f32[p] : 0, g = f32[p + 1] > 0 ? f32[p + 1] : 0, b = f32[p + 2] > 0 ? f32[p + 2] : 0;
    const v = Math.max(r, g, b);
    if (v < 1e-32) continue;
    let e = Math.floor(Math.log2(v)) + 1, sc = 2 ** -e;
    if (v * sc >= 1) { e++; sc *= 0.5; } else if (v * sc < 0.5) { e--; sc *= 2; }
    let eb = e + 128;
    if (eb <= 0) continue;
    if (eb > 255) { eb = 255; sc = 2 ** -127; }
    const s = sc * 256;
    out[p] = Math.min(255, Math.floor(r * s));
    out[p + 1] = Math.min(255, Math.floor(g * s));
    out[p + 2] = Math.min(255, Math.floor(b * s));
    out[p + 3] = eb;
  }
  return out;
}

/** Resolve any supported HDRI source (URL, .hdr bytes, or { width, height, data }) into linear RGBA Float32 pixels. */
export async function decodeHdriSource(source) {
  if (typeof source === 'string' || source instanceof URL) {
    const resp = await fetch(String(source));
    if (!resp.ok) throw new Error(`HDR fetch ${resp.status}`);
    return parseHDR(await resp.arrayBuffer());
  }
  if (source instanceof ArrayBuffer || ArrayBuffer.isView(source)) return parseHDR(source);
  if (source?.width > 0 && source?.height > 0 && source?.data) {
    const need = (source.width | 0) * (source.height | 0) * 4;
    if (source.data.length < need) throw new Error('HDR: pixels');
    return { width: source.width | 0, height: source.height | 0, data: source.data };
  }
  throw new TypeError('Unsupported HDRI source');
}

/** Decode, project L2 SH irradiance, and upload a mipmapped equirectangular reflection texture to WebGL 2. */
export async function buildGlHdri(gl, source, opts = {}, unit = 0) {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const parsed = await decodeHdriSource(source);
  const srcData = parsed.data instanceof Float32Array ? parsed.data : Float32Array.from(parsed.data);
  let workData = srcData;
  let extractedSun = null;
  if (opts.extractSun) {
    const ext = extractSunFromEquirect(parsed.width, parsed.height, srcData);
    if (ext.sun) { extractedSun = ext.sun; workData = ext.data; }
  }
  const sh = projectEquirectSH(parsed.width, parsed.height, workData);

  const sz = opts.size;
  let p2 = 1;
  while (p2 < parsed.width && p2 < 512) p2 <<= 1;
  const envW = Math.max(32, (Array.isArray(sz) ? sz[0] : sz > 0 ? sz : Math.max(128, Math.min(256, p2))) | 0);
  const envH = Math.max(16, (Array.isArray(sz) ? sz[1] : sz > 0 ? envW >> 1 : Math.max(64, envW >> 1)) | 0);
  const mipCount = Math.max(1, Math.min(opts.mipCount ?? 6, Math.floor(Math.log2(Math.max(envW, envH))) + 1));

  const tex = gl.createTexture();
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D, tex);

  let cur = resampleEquirect(workData, parsed.width, parsed.height, envW, envH);
  let w = envW, h = envH, isRgbe = false;
  const useFloat16 = Boolean(gl.RGBA16F && gl.HALF_FLOAT);

  for (let level = 0; level < mipCount; level++) {
    if (level > 0) {
      const nw = Math.max(1, w >> 1), nh = Math.max(1, h >> 1);
      cur = blurEquirect(resampleEquirect(cur, w, h, nw, nh), nw, nh);
      w = nw; h = nh;
    }
    if (useFloat16 && !isRgbe) {
      try {
        gl.texImage2D(gl.TEXTURE_2D, level, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, float32ToFloat16Array(cur));
      } catch {
        // Fallback to 8-bit RGBE if HALF_FLOAT texture upload is unsupported by this context.
        isRgbe = true;
      }
    }
    if (!useFloat16 || isRgbe) {
      gl.texImage2D(gl.TEXTURE_2D, level, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, float32ToRgbe8(cur));
    }
  }
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, isRgbe ? (mipCount > 1 ? gl.NEAREST_MIPMAP_NEAREST : gl.NEAREST) : (mipCount > 1 ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR));
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, isRgbe ? gl.NEAREST : gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  if (gl.TEXTURE_MAX_LEVEL !== undefined) gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAX_LEVEL, mipCount - 1);

  return {
    tex, sh, width: envW, height: envH, mipCount, isRgbe, isActive: true, extractedSun,
    bakeTimeMs: (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0,
    destroy() { if (tex) gl.deleteTexture(tex); },
  };
}
