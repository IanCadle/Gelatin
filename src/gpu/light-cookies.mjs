// @gelatin/engine/gpu/light-cookies — Lazy Light Cookies (Spot/Dir 2D + Point 6-Face Cube), IESNA LM-63 Profiles & B2 Per-Light Layer Masks (@group(3))
// Strictly WebGPU 1.0 baseline legal: 1 unified rgba16float texture_2d_array (<= 13 FS textures total) + 2 read-only storage buffers (<= 7 FS storage buffers total).
import { clamp, mat4, normalizeLight, warnOnce } from '../core/index.mjs';

export const LIGHT_EXT_STRIDE_FLOATS = 24;
export const LIGHT_EXT_STRIDE_BYTES = 96;
export const LIGHT_EXT_FLAGS = /* @__PURE__ */ Object.freeze({
  SPOT_2D: 1,
  DIR_2D: 2,
  POINT_CUBE6: 4,
  IES: 8,
  REPEAT: 16,
});

const DEFAULT_ATLAS_SIZE = 256;
const _f32Tmp = new Float32Array(1);
const _u32Tmp = new Uint32Array(_f32Tmp.buffer);

/** IEEE-754 float32 -> float16 (round-to-nearest-even, clamps Inf/NaN safely for rgba16float). */
export function float32ToFloat16(val) {
  if (!Number.isFinite(val)) return val > 0 ? 0x7bff : 0;
  _f32Tmp[0] = val;
  const x = _u32Tmp[0];
  const sign = (x >>> 16) & 0x8000;
  const exp = ((x >>> 23) & 0xff) - 112;
  let mant = x & 0x7fffff;
  if (exp <= 0) {
    if (exp < -10) return sign;
    const shift = 14 - exp;
    mant |= 0x800000;
    const roundBit = 1 << (shift - 1);
    const sticky = mant & (roundBit - 1);
    let bits = mant >>> shift;
    if ((mant & roundBit) && (sticky || (bits & 1))) bits++;
    return sign | bits;
  }
  if (exp >= 31) return sign | 0x7bff;
  const rounded = (exp << 10) + ((mant + 0x0fff + ((mant >>> 13) & 1)) >>> 13);
  return sign | Math.min(rounded, 0x7bff);
}

const srgbToLinear = (u8) => {
  const c = u8 / 255;
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
};

function perspectiveCookie(fovY, aspect, near, far) {
  const f = 1 / Math.tan(fovY * 0.5), nf = 1 / (near - far), out = new Float32Array(16);
  out[0] = f / Math.max(aspect, 1e-4);
  out[5] = f;
  out[10] = far * nf;
  out[11] = -1;
  out[14] = near * far * nf;
  return out;
}

function buildLocalBasis(dir) {
  const len = Math.hypot(dir[0], dir[1], dir[2]) || 1;
  const dx = dir[0] / len, dy = dir[1] / len, dz = dir[2] / len;
  const ux = Math.abs(dy) > 0.96 ? 0 : 0, uy = Math.abs(dy) > 0.96 ? 0 : 1, uz = Math.abs(dy) > 0.96 ? 1 : 0;
  let tx = uy * dz - uz * dy, ty = uz * dx - ux * dz, tz = ux * dy - uy * dx;
  const tl = Math.hypot(tx, ty, tz) || 1;
  tx /= tl; ty /= tl; tz /= tl;
  const bx = dy * tz - dz * ty, by = dz * tx - dx * tz, bz = dx * ty - dy * tx;
  return { t: [tx, ty, tz], b: [bx, by, bz], d: [dx, dy, dz] };
}

function writeRowBasisMat4(out, off, t, b, d) {
  // Column-major mat4 whose upper 3x3 has rows (t, b, d) so (M * vec4(v, 0)).xyz = vec3(dot(t,v), dot(b,v), dot(d,v)).
  out[off + 0] = t[0]; out[off + 1] = b[0]; out[off + 2] = d[0]; out[off + 3] = 0;
  out[off + 4] = t[1]; out[off + 5] = b[1]; out[off + 6] = d[1]; out[off + 7] = 0;
  out[off + 8] = t[2]; out[off + 9] = b[2]; out[off + 10] = d[2]; out[off + 11] = 0;
  out[off + 12] = 0; out[off + 13] = 0; out[off + 14] = 0; out[off + 15] = 1;
}

function writeDirCookieMat4(out, off, posRel, dir, size) {
  const { t, b, d } = buildLocalBasis(dir);
  const sw = Array.isArray(size) ? Number(size[0]) || 20 : Number(size) || 20;
  const sh = Array.isArray(size) ? Number(size[1] ?? size[0]) || sw : sw;
  const invW = 2 / Math.max(sw, 1e-4), invH = 2 / Math.max(sh, 1e-4);
  const rx = t[0] * invW, ry = t[1] * invW, rz = t[2] * invW;
  const ux = b[0] * invH, uy = b[1] * invH, uz = b[2] * invH;
  out[off + 0] = rx; out[off + 1] = ux; out[off + 2] = d[0]; out[off + 3] = 0;
  out[off + 4] = ry; out[off + 5] = uy; out[off + 6] = d[1]; out[off + 7] = 0;
  out[off + 8] = rz; out[off + 9] = uz; out[off + 10] = d[2]; out[off + 11] = 0;
  out[off + 12] = -(rx * posRel[0] + ry * posRel[1] + rz * posRel[2]);
  out[off + 13] = -(ux * posRel[0] + uy * posRel[1] + uz * posRel[2]);
  out[off + 14] = -(d[0] * posRel[0] + d[1] * posRel[1] + d[2] * posRel[2]);
  out[off + 15] = 1;
}

function writeIdentityMat4(out, off) {
  out.fill(0, off, off + 16);
  out[off] = out[off + 5] = out[off + 10] = out[off + 15] = 1;
}

function findBracket(arr, value) {
  const n = arr.length;
  if (n <= 1 || value <= arr[0]) return [0, 0, 0];
  if (value >= arr[n - 1]) return [n - 1, n - 1, 0];
  let lo = 0, hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (arr[mid] <= value) lo = mid;
    else hi = mid;
  }
  const span = arr[hi] - arr[lo];
  return [lo, hi, span > 1e-7 ? (value - arr[lo]) / span : 0];
}

/**
 * Zero-dependency IESNA LM-63 (1986/1991/1995/2002/2019) ASCII photometric parser.
 * Supports TILT=NONE, TILT=INCLUDE, Type C/B/A photometry, and all 4 horizontal symmetry modes
 * (1 angle axial, 0..90 quadrant, 0..180 bilateral, 0..360 asymmetric).
 */
export function parseIesProfile(input) {
  if (!input) throw new Error('[Gelatin] parseIesProfile: empty input');
  let verticalAngles, horizontalAngles, candela, photometricType = 1, lumensPerLamp = -1, numLamps = 1, candelaMultiplier = 1;
  if (typeof input === 'object' && !(input instanceof ArrayBuffer) && !ArrayBuffer.isView(input)) {
    verticalAngles = Float32Array.from(input.verticalAngles ?? [0, 90]);
    horizontalAngles = Float32Array.from(input.horizontalAngles ?? [0]);
    candela = Float32Array.from(input.candela ?? [1, 0]);
    photometricType = Number(input.photometricType) || 1;
    lumensPerLamp = Number(input.lumensPerLamp ?? -1);
    numLamps = Number(input.numLamps ?? 1);
    candelaMultiplier = Number(input.candelaMultiplier ?? 1);
    if (candelaMultiplier !== 1) for (let i = 0; i < candela.length; i++) candela[i] *= candelaMultiplier;
  } else {
    let text;
    if (typeof input === 'string') text = input;
    else if (input instanceof ArrayBuffer) text = new TextDecoder().decode(new Uint8Array(input));
    else text = new TextDecoder().decode(new Uint8Array(input.buffer, input.byteOffset, input.byteLength));
    const lines = text.replace(/\r\n?/g, '\n').split('\n');
    let tiltIdx = -1, tiltVal = 'NONE';
    for (let i = 0; i < lines.length; i++) {
      const m = /^\s*TILT\s*=\s*(\S+)/i.exec(lines[i]);
      if (m) { tiltIdx = i; tiltVal = m[1].toUpperCase(); break; }
    }
    if (tiltIdx < 0) throw new Error('[Gelatin] parseIesProfile: missing TILT= header in IESNA LM-63 data');
    let bodyStart = tiltIdx + 1;
    if (tiltVal === 'INCLUDE') {
      // Skip lamp-to-luminaire geometry, pair count, angles, multipliers.
      const tiltTokens = [];
      let need = 2;
      while (bodyStart < lines.length && tiltTokens.length < need) {
        const parts = lines[bodyStart++].trim().split(/[\s,]+/).filter(Boolean);
        for (const p of parts) {
          tiltTokens.push(Number(p));
          if (tiltTokens.length === 2) need = 2 + Math.max(0, Math.round(tiltTokens[1])) * 2;
        }
      }
    }
    const nums = [];
    for (let i = bodyStart; i < lines.length; i++) {
      const trimmed = lines[i].trim();
      if (!trimmed) continue;
      const parts = trimmed.split(/[\s,]+/);
      for (let j = 0; j < parts.length; j++) {
        const v = Number(parts[j]);
        if (Number.isFinite(v)) nums.push(v);
      }
    }
    if (nums.length < 13) throw new Error('[Gelatin] parseIesProfile: truncated LM-63 numeric header');
    numLamps = nums[0];
    lumensPerLamp = nums[1];
    candelaMultiplier = nums[2];
    const nV = Math.max(1, Math.round(nums[3]));
    const nH = Math.max(1, Math.round(nums[4]));
    photometricType = Math.round(nums[5]) || 1;
    const ballastFactor = nums[10] > 0 ? nums[10] : 1;
    const futureUse = nums[11] > 0 ? nums[11] : 1;
    const totalScale = (Number.isFinite(candelaMultiplier) && candelaMultiplier > 0 ? candelaMultiplier : 1) * ballastFactor * futureUse;
    const expected = 13 + nV + nH + nV * nH;
    if (nums.length < expected) {
      throw new Error(`[Gelatin] parseIesProfile: expected at least ${expected} numbers (nV=${nV}, nH=${nH}), got ${nums.length}`);
    }
    verticalAngles = new Float32Array(nV);
    for (let i = 0; i < nV; i++) verticalAngles[i] = nums[13 + i];
    horizontalAngles = new Float32Array(nH);
    for (let i = 0; i < nH; i++) horizontalAngles[i] = nums[13 + nV + i];
    candela = new Float32Array(nH * nV);
    const base = 13 + nV + nH;
    for (let i = 0; i < nH * nV; i++) candela[i] = Math.max(0, nums[base + i] * totalScale);
  }

  const nV = verticalAngles.length, nH = horizontalAngles.length;
  let peakCandela = 0;
  for (let i = 0; i < candela.length; i++) if (candela[i] > peakCandela) peakCandela = candela[i];
  const maxV = verticalAngles[nV - 1], minV = verticalAngles[0];
  const maxH = horizontalAngles[nH - 1], minH = horizontalAngles[0];
  const isBilateral90_270 = nH > 1 && minH >= 89.999 && maxH <= 270.001;
  const symmetry = nH <= 1 ? 'axial'
    : isBilateral90_270 ? 'bilateral_90_270'
    : maxH <= 90.001 ? 'quadrant'
    : maxH <= 180.001 ? 'bilateral'
    : 'full';
  const DEG2RAD = Math.PI / 180;
  const RAD2DEG = 180 / Math.PI;

  const sample = (thetaDeg, phiDeg = 0) => {
    // Convert Type B (2: floodlight) and Type A (3: automotive) photometry from Type C query (theta, phi)
    // where +Z is beam axis (theta = 0), +X is horizontal, +Y is vertical.
    if (photometricType === 2 || photometricType === 3) {
      const thR = clamp(thetaDeg, 0, 180) * DEG2RAD;
      const phR = phiDeg * DEG2RAD;
      const sTh = Math.sin(thR);
      const dx = sTh * Math.cos(phR);
      const dy = sTh * Math.sin(phR);
      const dz = Math.cos(thR);
      let vAng = photometricType === 2
        ? Math.asin(clamp(dy, -1, 1)) * RAD2DEG
        : Math.atan2(dy, dz) * RAD2DEG;
      let hAng = photometricType === 2
        ? Math.atan2(dx, dz) * RAD2DEG
        : Math.asin(clamp(dx, -1, 1)) * RAD2DEG;
      if (minH >= -1e-4 && hAng < 0) hAng = -hAng;
      if (minV >= -1e-4 && vAng < 0) vAng = -vAng;
      if (vAng < minV - 1e-4 || vAng > maxV + 1e-4) return 0;
      if (nH > 1 && (hAng < minH - 1e-4 || hAng > maxH + 1e-4)) return 0;
      const [v0, v1, vt] = findBracket(verticalAngles, vAng);
      const [h0, h1, ht] = nH > 1 ? findBracket(horizontalAngles, hAng) : [0, 0, 0];
      const c00 = candela[h0 * nV + v0], c01 = candela[h0 * nV + v1];
      const c10 = candela[h1 * nV + v0], c11 = candela[h1 * nV + v1];
      const a = c00 + (c01 - c00) * vt;
      const b = c10 + (c11 - c10) * vt;
      return a + (b - a) * ht;
    }

    const theta = clamp(thetaDeg, 0, 180);
    // Above max vertical angle (e.g. > 90 deg on downlights) or below min vertical angle (e.g. uplight-only > 90 deg): 0 candela.
    if (theta > maxV + 1e-4 && maxV < 179.9) return 0;
    if (theta < minV - 1e-4 && minV > 0.1) return 0;
    const [v0, v1, vt] = findBracket(verticalAngles, theta);
    let h0 = 0, h1 = 0, ht = 0;
    if (nH > 1) {
      let phi = ((phiDeg % 360) + 360) % 360;
      if (symmetry === 'bilateral_90_270') {
        if (phi < 90) phi = 180 - phi;
        else if (phi > 270) phi = 540 - phi;
        [h0, h1, ht] = findBracket(horizontalAngles, phi);
      } else if (symmetry === 'quadrant') {
        if (phi > 270) phi = 360 - phi;
        else if (phi > 180) phi = phi - 180;
        else if (phi > 90) phi = 180 - phi;
        [h0, h1, ht] = findBracket(horizontalAngles, phi);
      } else if (symmetry === 'bilateral') {
        if (phi > 180) phi = 360 - phi;
        [h0, h1, ht] = findBracket(horizontalAngles, phi);
      } else {
        // Full 0..360 asymmetric with wraparound across 360->0 when maxH < 360.
        if (phi > maxH && maxH < 360) {
          const span = (horizontalAngles[0] + 360) - maxH;
          h0 = nH - 1; h1 = 0; ht = span > 1e-7 ? (phi - maxH) / span : 0;
        } else {
          [h0, h1, ht] = findBracket(horizontalAngles, phi);
        }
      }
    }
    const c00 = candela[h0 * nV + v0], c01 = candela[h0 * nV + v1];
    const c10 = candela[h1 * nV + v0], c11 = candela[h1 * nV + v1];
    const a = c00 + (c01 - c00) * vt;
    const b = c10 + (c11 - c10) * vt;
    return a + (b - a) * ht;
  };

  const bakeLut = (w = 256, h = 64, opts = null) => {
    const normalize = opts?.normalize !== false;
    const invPeak = normalize && peakCandela > 1e-9 ? 1 / peakCandela : 1;
    const data = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      const phiDeg = ((y + 0.5) / h) * 360;
      const row = y * w;
      for (let x = 0; x < w; x++) {
        const thetaDeg = ((x + 0.5) / w) * 180;
        data[row + x] = sample(thetaDeg, phiDeg) * invPeak;
      }
    }
    return { width: w, height: h, data, peakCandela };
  };

  return {
    numLamps, lumensPerLamp, candelaMultiplier, photometricType, symmetry,
    verticalAngles, horizontalAngles, candela, peakCandela,
    sample, bakeLut,
  };
}

/** Bake a 1-channel Float32 LUT or RGBA/RGB pixel buffer into an `atlasSize x atlasSize` `rgba16float` (`Uint16Array`) slice. */
function encodeSliceF16(src, atlasSize) {
  const out = new Uint16Array(atlasSize * atlasSize * 4);
  if (!src) {
    const one = float32ToFloat16(1);
    for (let i = 0; i < out.length; i++) out[i] = one;
    return out;
  }
  // 1-channel IES LUT { width, height, data: Float32Array }
  if (src.isIesLut && src.data) {
    const sw = src.width, sh = src.height, d = src.data;
    const one = float32ToFloat16(1);
    for (let y = 0; y < atlasSize; y++) {
      const fy = ((y + 0.5) / atlasSize) * sh - 0.5;
      const y0 = clamp(Math.floor(fy), 0, sh - 1), y1 = clamp(y0 + 1, 0, sh - 1), wy = clamp(fy - y0, 0, 1);
      for (let x = 0; x < atlasSize; x++) {
        const fx = ((x + 0.5) / atlasSize) * sw - 0.5;
        const x0 = clamp(Math.floor(fx), 0, sw - 1), x1 = clamp(x0 + 1, 0, sw - 1), wx = clamp(fx - x0, 0, 1);
        const v00 = d[y0 * sw + x0], v10 = d[y0 * sw + x1], v01 = d[y1 * sw + x0], v11 = d[y1 * sw + x1];
        const v = (v00 + (v10 - v00) * wx) * (1 - wy) + (v01 + (v11 - v01) * wx) * wy;
        const h16 = float32ToFloat16(Math.max(0, v));
        const o = (y * atlasSize + x) * 4;
        out[o] = out[o + 1] = out[o + 2] = h16;
        out[o + 3] = one;
      }
    }
    return out;
  }
  // Raw RGBA/RGB pixel descriptor { rgba|data, width, height, linear? }
  const px = src.rgba ?? src.data;
  const sw = src.width | 0, sh = src.height | 0;
  if (px && sw > 0 && sh > 0) {
    const isF32 = px instanceof Float32Array;
    const ch = px.length >= sw * sh * 4 ? 4 : 3;
    const linear = Boolean(src.linear || isF32);
    const read = (idx) => {
      const r = px[idx], g = px[idx + 1], b = px[idx + 2], a = ch === 4 ? px[idx + 3] : (isF32 ? 1 : 255);
      return linear
        ? [isF32 ? r : r / 255, isF32 ? g : g / 255, isF32 ? b : b / 255, isF32 ? a : a / 255]
        : [srgbToLinear(r), srgbToLinear(g), srgbToLinear(b), a / 255];
    };
    for (let y = 0; y < atlasSize; y++) {
      const fy = ((y + 0.5) / atlasSize) * sh - 0.5;
      const y0 = clamp(Math.floor(fy), 0, sh - 1), y1 = clamp(y0 + 1, 0, sh - 1), wy = clamp(fy - y0, 0, 1);
      for (let x = 0; x < atlasSize; x++) {
        const fx = ((x + 0.5) / atlasSize) * sw - 0.5;
        const x0 = clamp(Math.floor(fx), 0, sw - 1), x1 = clamp(x0 + 1, 0, sw - 1), wx = clamp(fx - x0, 0, 1);
        const c00 = read((y0 * sw + x0) * ch), c10 = read((y0 * sw + x1) * ch);
        const c01 = read((y1 * sw + x0) * ch), c11 = read((y1 * sw + x1) * ch);
        const o = (y * atlasSize + x) * 4;
        for (let k = 0; k < 4; k++) {
          const v = (c00[k] + (c10[k] - c00[k]) * wx) * (1 - wy) + (c01[k] + (c11[k] - c01[k]) * wx) * wy;
          out[o + k] = float32ToFloat16(v);
        }
      }
    }
    return out;
  }
  const one = float32ToFloat16(1);
  for (let i = 0; i < out.length; i++) out[i] = one;
  return out;
}

function drawableToRgba(src, atlasSize) {
  if (!src || typeof src !== 'object') return null;
  if (src.rgba || (src.data && src.width > 0 && src.height > 0)) return src;
  const w = src.videoWidth ?? src.naturalWidth ?? src.displayWidth ?? src.width ?? 0;
  const h = src.videoHeight ?? src.naturalHeight ?? src.displayHeight ?? src.height ?? 0;
  if (!(w > 0 && h > 0)) return null;
  if (typeof OffscreenCanvas !== 'undefined') {
    const c = new OffscreenCanvas(atlasSize, atlasSize);
    const ctx = c.getContext('2d');
    if (ctx) {
      ctx.drawImage(src, 0, 0, atlasSize, atlasSize);
      const id = ctx.getImageData(0, 0, atlasSize, atlasSize);
      return { rgba: id.data, width: atlasSize, height: atlasSize };
    }
  } else if (typeof document !== 'undefined') {
    const c = document.createElement('canvas');
    c.width = atlasSize; c.height = atlasSize;
    const ctx = c.getContext('2d');
    if (ctx) {
      ctx.drawImage(src, 0, 0, atlasSize, atlasSize);
      const id = ctx.getImageData(0, 0, atlasSize, atlasSize);
      return { rgba: id.data, width: atlasSize, height: atlasSize };
    }
  }
  return null;
}

/** WGSL `@group(3)` declarations + cookie projection + 6-face cube cookie + IES polar lookup + B2 light layer mask check. */
export const LIGHT_EXT_WGSL_DECL = `struct LightExtGpu{projMatrix:mat4x4f,layerMask:u32,cookieLayer:i32,iesLayer:i32,flags:u32,params:vec4f};
@group(3)@binding(0)var<storage,read>lightExt:array<LightExtGpu>;
@group(3)@binding(1)var<storage,read>pickLayerMasks:array<u32>;
@group(3)@binding(2)var cookieIesAtlas:texture_2d_array<f32>;
@group(3)@binding(3)var cookieIesSamp:sampler;
fn g4ObjMask(pid:u32)->u32{let n=arrayLength(&pickLayerMasks);if(n==0u){return 1u;}return pickLayerMasks[min(pid&0xfffffu,n-1u)];}
fn dirToCubeFaceUv(d:vec3f)->vec3f{let a=abs(d);var f=0.0;var u=0.0;var v=0.0;var m=1.0;
if(a.x>=a.y&&a.x>=a.z){m=max(a.x,1e-5);if(d.x>=0.0){f=0.0;u=-d.z;v=-d.y;}else{f=1.0;u=d.z;v=-d.y;}}
else if(a.y>=a.x&&a.y>=a.z){m=max(a.y,1e-5);if(d.y>=0.0){f=2.0;u=d.x;v=d.z;}else{f=3.0;u=d.x;v=-d.z;}}
else{m=max(a.z,1e-5);if(d.z>=0.0){f=4.0;u=d.x;v=-d.y;}else{f=5.0;u=-d.x;v=-d.y;}}
return vec3f(u/m*0.5+0.5,v/m*0.5+0.5,f);}
fn evalLightExtMod(li:u32,wp:vec3f,L:vec3f,objMask:u32,lDir:vec3f)->vec4f{
let nE=arrayLength(&lightExt);if(li>=nE){return vec4f(1.0);}
let ex=lightExt[li];if((objMask&ex.layerMask)==0u){return vec4f(0.0);}
var mul=vec3f(1.0);let fl=ex.flags;
if((fl&3u)!=0u&&ex.cookieLayer>=0){
  let cp=ex.projMatrix*vec4f(wp,1.0);
  if((fl&1u)!=0u&&cp.w<=1e-5){return vec4f(0.0);}
  let ndc=cp.xy/max(abs(cp.w),1e-5);
  var uv=vec2f(ndc.x*0.5+0.5,0.5-ndc.y*0.5);
  if((fl&16u)!=0u){uv=fract(uv);}
  else if(uv.x<0.0||uv.x>1.0||uv.y<0.0||uv.y>1.0){mul*=mix(vec3f(1.0),vec3f(0.0),ex.params.x);uv=vec2f(-1.0);}
  if(uv.x>=0.0){let ck=textureSampleLevel(cookieIesAtlas,cookieIesSamp,clamp(uv,vec2f(0.001),vec2f(0.999)),u32(ex.cookieLayer),0.0).rgb;mul*=mix(vec3f(1.0),ck,ex.params.x);}
}else if((fl&4u)!=0u&&ex.cookieLayer>=0){
  let lLoc=(ex.projMatrix*vec4f(-L,0.0)).xyz;
  let cf=dirToCubeFaceUv(lLoc);
  let ck=textureSampleLevel(cookieIesAtlas,cookieIesSamp,clamp(cf.xy,vec2f(0.001),vec2f(0.999)),u32(ex.cookieLayer)+u32(cf.z),0.0).rgb;
  mul*=mix(vec3f(1.0),ck,ex.params.x);
}
if((fl&8u)!=0u&&ex.iesLayer>=0){
  var lIes:vec3f;
  if((fl&7u)==0u){lIes=(ex.projMatrix*vec4f(-L,0.0)).xyz;}
  else{let dn=safeNormalize(lDir,vec3f(0.0,-1.0,0.0));let uA=select(vec3f(0.0,1.0,0.0),vec3f(0.0,0.0,1.0),abs(dn.y)>0.96);let tA=safeNormalize(cross(uA,dn),vec3f(1.0,0.0,0.0));let bA=cross(dn,tA);lIes=vec3f(dot(-L,tA),dot(-L,bA),dot(-L,dn));}
  let ln=safeNormalize(lIes,vec3f(0.0,0.0,1.0));
  let th=acos(clamp(ln.z,-1.0,1.0))*INV_PI;
  let ph=fract(atan2(ln.y,ln.x)*(1.0/TWO_PI));
  let iv=textureSampleLevel(cookieIesAtlas,cookieIesSamp,vec2f(clamp(th,0.001,0.999),ph),u32(ex.iesLayer),0.0).r*ex.params.y;
  mul*=vec3f(max(iv,0.0));
}
return vec4f(mul,1.0);}
fn evPtFastExt(lt:PointLightGpu,li:u32,pid:u32,wp:vec3f,Ng:vec3f,N:vec3f,T:vec3f,B:vec3f,V:vec3f,bp:BrdfPrep,recSh:bool)->vec3f{
if(lt.spotExtra.w<0.5){return vec3f(0.0);}
let om=g4ObjMask(pid);let nE=arrayLength(&lightExt);if(li<nE&&(om&lightExt[li].layerMask)==0u){return vec3f(0.0);}
var L:vec3f;var at=lt.colorPower.w;
if(lt.spotExtra.w>1.5){L=safeNormalize(-lt.dirCos.xyz,vec3f(0.0,1.0,0.0));}
else{let tl=lt.posRange.xyz-wp;let d2=dot(tl,tl);let rn=max(lt.posRange.w,0.25);let rn2=rn*rn;if(d2>=rn2){return vec3f(0.0);}
L=tl*inverseSqrt(max(d2,1e-4));if(dot(N,L)<=0.0&&!(G4_SSS&&bp.ss>0.005)&&!(G4_COAT&&bp.cc>0.005&&dot(bp.Nc,L)>0.0)){return vec3f(0.0);}
let rr=d2/rn2;let wn=max(1.0-rr*rr,0.0);at=(at*wn*wn)/(d2+max(lt.spotExtra.y*lt.spotExtra.y,0.08));
if(lt.dirCos.w>-1.5){at*=smoothstep(lt.dirCos.w,max(lt.spotExtra.x,lt.dirCos.w+0.001),dot(-L,safeNormalize(lt.dirCos.xyz,vec3f(0.0,-1.0,0.0))));}
if(at<=1e-4){return vec3f(0.0);}
if(G4_LAMP_SHADOWS&&recSh&&abs(lt.spotExtra.z)>0.5){at*=evLocSh(wp,Ng,lt.spotExtra.z,lt.posRange.xyz);}}
let em=evalLightExtMod(li,wp,L,om,lt.dirCos.xyz);if(em.w<=0.0){return vec3f(0.0);}
return evalBrdfFast(N,T,B,V,L,dot(N,L),bp)*(lt.colorPower.rgb*em.rgb*at);}`;

const SUN_ORIG = 'var dR=evalBrdfFast(N,T,B,V,sd,dot(N,sd),bp)*(u_frame.sunColorAmb.rgb*(u_frame.sunDirPower.w*sh));';
const SUN_EXT = `${SUN_ORIG}if(G4_LIGHT_EXT){let sM=evalLightExtMod(u_frame.modeParams.z,wp,sd,g4ObjMask(i.pickId),-sd);dR*=sM.rgb*sM.w;}`;
const PT_UNI_ORIG = 'dR+=evPtFast(u_frame.lights[li],wp,Ng,N,T,B,V,bp,rS);';
const PT_UNI_EXT = 'if(G4_LIGHT_EXT){dR+=evPtFastExt(u_frame.lights[li],li,i.pickId,wp,Ng,N,T,B,V,bp,rS);}else{dR+=evPtFast(u_frame.lights[li],wp,Ng,N,T,B,V,bp,rS);}';
const PT_CL_ORIG = 'dR+=evPtFast(clusterLights[clusterIndices[cl.x+ci]],wp,Ng,N,T,B,V,bp,rS);';
const PT_CL_EXT = 'let cI=clusterIndices[cl.x+ci];if(G4_LIGHT_EXT){dR+=evPtFastExt(clusterLights[cI],cI,i.pickId,wp,Ng,N,T,B,V,bp,rS);}else{dR+=evPtFast(clusterLights[cI],wp,Ng,N,T,B,V,bp,rS);}';

/** Inject `@group(3)` light cookie/IES/layerMask WGSL into any PBR shader containing `/*G4_LEXT*\/`. */
export function injectLightExtWgsl(code) {
  if (!code || !code.includes('/*G4_LEXT*/')) return code;
  return code
    .replace('/*G4_LEXT*/', LIGHT_EXT_WGSL_DECL)
    .replace(SUN_ORIG, SUN_EXT)
    .replace(PT_UNI_ORIG, PT_UNI_EXT)
    .replace(PT_CL_ORIG, PT_CL_EXT);
}

/**
 * Manages the unified `@group(3)` `cookieIesAtlas` (`rgba16float` `2d-array`), `lightExt` storage buffer,
 * and `pickLayerMasks` storage buffer. Lazy-allocated only when B2 light layers or B4 cookies/IES are used.
 */
export class LightCookieSystem {
  constructor(device, layout, opts = {}) {
    this.device = device;
    this.layout = layout;
    this.atlasSize = clamp(Number(opts.atlasSize) || DEFAULT_ATLAS_SIZE, 64, 1024);
    this.onReady = opts.onReady ?? null;
    this.disposed = false;
    this.sliceCount = 0;
    this.hasActive = false;
    this._atlas = null;
    this._atlasView = null;
    this._atlasCapacity = 0;
    this._sampler = device.createSampler({
      magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear',
      addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge',
    });
    this._lightExtBuf = null;
    this._lightExtCap = 0;
    this._lightExtData = new ArrayBuffer(LIGHT_EXT_STRIDE_BYTES * 16);
    this._lightExtF32 = new Float32Array(this._lightExtData);
    this._lightExtU32 = new Uint32Array(this._lightExtData);
    this._lightExtI32 = new Int32Array(this._lightExtData);
    this._pickMaskBuf = null;
    this._pickMaskCap = 0;
    this._pickMaskVer = -1;
    this._bindGroup = null;
    this._bgDirty = true;
    // Cached decoded resources (preserved across syncs & TDR recovery!).
    this._iesCache = new Map();       // raw input -> { profile, f16, slice }
    this._cookieCache = new Map();    // raw source -> { slicesF16: Uint16Array[], count: 1|6, slice, pending?: Promise }
    this._urlLoading = new Map();
    this._allocAtlas(1);
    this._ensureLightExtBuf(4);
    this._ensurePickMaskBuf(Uint32Array.of(1));
  }

  _allocAtlas(minSlices, prevSlices = this.sliceCount) {
    const want = Math.max(1, minSlices);
    if (this._atlas && this._atlasCapacity >= want) return false;
    const oldCap = this._atlasCapacity;
    const cap = Math.max(want, oldCap ? oldCap * 2 : 1);
    const oldAtlas = this._atlas;
    const tex = this.device.createTexture({
      label: 'cookie-ies-atlas',
      size: [this.atlasSize, this.atlasSize, cap],
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC,
    });
    const copyLayers = Math.min(Math.max(0, prevSlices | 0), oldAtlas?.depthOrArrayLayers ?? oldCap);
    if (oldAtlas && copyLayers > 0) {
      const enc = this.device.createCommandEncoder();
      enc.copyTextureToTexture({ texture: oldAtlas }, { texture: tex }, [this.atlasSize, this.atlasSize, copyLayers]);
      this.device.queue.submit([enc.finish()]);
      oldAtlas.destroy();
    } else {
      oldAtlas?.destroy();
    }
    this._atlas = tex;
    this._atlasView = tex.createView({ dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: cap });
    this._atlasCapacity = cap;
    this._bgDirty = true;
    return true;
  }

  _reserveSlices(count) {
    const slice = this.sliceCount;
    this.sliceCount += count;
    this._allocAtlas(this.sliceCount, slice);
    return slice;
  }

  _uploadSlice(layer, f16) {
    this.device.queue.writeTexture(
      { texture: this._atlas, origin: [0, 0, layer] },
      f16,
      { bytesPerRow: this.atlasSize * 8, rowsPerImage: this.atlasSize },
      [this.atlasSize, this.atlasSize, 1],
    );
  }

  _ensureLightExtBuf(count) {
    const need = Math.max(1, count);
    if (this._lightExtF32.length < need * LIGHT_EXT_STRIDE_FLOATS) {
      this._lightExtData = new ArrayBuffer(need * LIGHT_EXT_STRIDE_BYTES);
      this._lightExtF32 = new Float32Array(this._lightExtData);
      this._lightExtU32 = new Uint32Array(this._lightExtData);
      this._lightExtI32 = new Int32Array(this._lightExtData);
    }
    if (!this._lightExtBuf || this._lightExtCap < need) {
      this._lightExtBuf?.destroy();
      const cap = Math.max(need, this._lightExtCap ? this._lightExtCap * 2 : 8);
      this._lightExtBuf = this.device.createBuffer({
        label: 'light-ext-storage',
        size: cap * LIGHT_EXT_STRIDE_BYTES,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      this._lightExtCap = cap;
      this._bgDirty = true;
    }
  }

  _ensurePickMaskBuf(data) {
    const arr = data?.length ? data : Uint32Array.of(1);
    const needGrow = !this._pickMaskBuf || this._pickMaskCap < arr.length;
    if (needGrow) {
      this._pickMaskBuf?.destroy();
      const cap = Math.max(arr.length, this._pickMaskCap ? this._pickMaskCap * 2 : 16);
      this._pickMaskBuf = this.device.createBuffer({
        label: 'pick-layer-masks',
        size: cap * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      this._pickMaskCap = cap;
      this._bgDirty = true;
      const init = new Uint32Array(cap);
      init.fill(1);
      init.set(arr, 0);
      this.device.queue.writeBuffer(this._pickMaskBuf, 0, init);
      return;
    }
    this.device.queue.writeBuffer(this._pickMaskBuf, 0, arr);
  }

  _resolveIesSlice(rawIes, useRawCandela = false) {
    if (rawIes == null) return { layer: -1, peak: 1 };
    const key = typeof rawIes === 'string' ? `${useRawCandela ? 'R:' : 'N:'}${rawIes}` : rawIes;
    let rec = this._iesCache.get(key);
    if (!rec) {
      const profile = typeof rawIes === 'object' && typeof rawIes.bakeLut === 'function' ? rawIes : parseIesProfile(rawIes);
      const lut = profile.bakeLut(256, 64, { normalize: !useRawCandela });
      const f16 = encodeSliceF16({ isIesLut: true, width: lut.width, height: lut.height, data: lut.data }, this.atlasSize);
      const slice = this._reserveSlices(1);
      this._uploadSlice(slice, f16);
      rec = { profile, f16, slice, peak: profile.peakCandela || 1 };
      this._iesCache.set(key, rec);
    } else if (rec.slice < 0) {
      rec.slice = this._reserveSlices(1);
      this._uploadSlice(rec.slice, rec.f16);
    }
    return { layer: rec.slice, peak: rec.peak };
  }

  _resolveCookieSlice(rawCookie, isPoint) {
    if (rawCookie == null) return { layer: -1, isCube: false };
    let rec = this._cookieCache.get(rawCookie);
    if (rec && rec.slice >= 0) return { layer: rec.slice, isCube: rec.count === 6 };
    const faces = Array.isArray(rawCookie) && rawCookie.length === 6 ? rawCookie
      : Array.isArray(rawCookie?.faces) && rawCookie.faces.length === 6 ? rawCookie.faces : null;
    if (faces) {
      const slicesF16 = faces.map((f) => encodeSliceF16(drawableToRgba(f, this.atlasSize) ?? f, this.atlasSize));
      const slice = this._reserveSlices(6);
      for (let i = 0; i < 6; i++) this._uploadSlice(slice + i, slicesF16[i]);
      rec = { slicesF16, count: 6, slice };
      this._cookieCache.set(rawCookie, rec);
      return { layer: slice, isCube: true };
    }
    // Async URL cookie fetch (decoded once and uploaded on completion).
    if (typeof rawCookie === 'string' && typeof fetch === 'function' && typeof createImageBitmap === 'function') {
      if (!this._urlLoading.has(rawCookie)) {
        const prom = fetch(rawCookie).then((res) => {
          if (!res.ok) throw new Error(`HTTP ${res.status} ${res.statusText || ''}`.trim());
          return res.blob();
        }).then((b) => createImageBitmap(b)).then((bmp) => {
          if (this.disposed) { bmp.close?.(); return; }
          const rgba = drawableToRgba(bmp, this.atlasSize);
          bmp.close?.();
          const f16 = encodeSliceF16(rgba, this.atlasSize);
          const slice = this._reserveSlices(1);
          this._uploadSlice(slice, f16);
          this._cookieCache.set(rawCookie, { slicesF16: [f16], count: 1, slice });
          this._urlLoading.delete(rawCookie);
          this._bgDirty = true;
          this.onReady?.();
        }).catch((err) => {
          this._urlLoading.delete(rawCookie);
          warnOnce(`cookie-url-fail:${rawCookie}`, `LightCookieSystem: failed to load cookie URL "${rawCookie}" (${err?.message ?? err}); light left unmasked.`);
        });
        this._urlLoading.set(rawCookie, prom);
      }
      return { layer: -1, isCube: false };
    }
    if (rec && rec.slicesF16) {
      const slice = this._reserveSlices(rec.count);
      for (let i = 0; i < rec.count; i++) this._uploadSlice(slice + i, rec.slicesF16[i]);
      rec.slice = slice;
      return { layer: slice, isCube: rec.count === 6 };
    }
    const px = drawableToRgba(rawCookie, this.atlasSize) ?? rawCookie;
    const f16 = encodeSliceF16(px, this.atlasSize);
    const count = isPoint ? 6 : 1;
    const slice = this._reserveSlices(count);
    for (let i = 0; i < count; i++) this._uploadSlice(slice + i, f16);
    rec = { slicesF16: Array.from({ length: count }, () => f16), count, slice };
    this._cookieCache.set(rawCookie, rec);
    return { layer: slice, isCube: count === 6 };
  }

  /** Sync all scene lights + sun entry + `pickLayerMasks` to `@group(3)`. Sun entry lives at index `lights.length` (`arrayLength(&lightExt) - 1`). */
  sync(lights = [], env = null, rteOrigin = null, world = null) {
    if (this.disposed) return null;
    const n = lights?.length ?? 0;
    const total = n + 1; // [0..n-1] = scene lights, [n] = sun entry
    this._ensureLightExtBuf(total);
    const ox = rteOrigin ? rteOrigin[0] : 0, oy = rteOrigin ? rteOrigin[1] : 0, oz = rteOrigin ? rteOrigin[2] : 0;
    const f32 = this._lightExtF32, u32 = this._lightExtU32, i32 = this._lightExtI32;

    for (let i = 0; i < n; i++) {
      const o = i * LIGHT_EXT_STRIDE_FLOATS;
      const raw = lights[i];
      writeIdentityMat4(f32, o);
      u32[o + 16] = 1;
      i32[o + 17] = -1;
      i32[o + 18] = -1;
      u32[o + 19] = 0;
      f32[o + 20] = 1; f32[o + 21] = 1; f32[o + 22] = 0.05; f32[o + 23] = 100;
      if (!raw || raw.enabled === false) continue;

      const l = normalizeLight(raw, i);
      if (!l) continue;
      u32[o + 16] = l.layerMask >>> 0;
      let flags = 0;
      const cookieInt = raw.cookieIntensity != null ? Math.max(0, Number(raw.cookieIntensity)) : 1;
      const iesScale = raw.iesIntensityScale != null ? Math.max(0, Number(raw.iesIntensityScale)) : 1;
      const posRel = [l.pos[0] - ox, l.pos[1] - oy, l.pos[2] - oz];

      if (l.cookie != null) {
        const ck = this._resolveCookieSlice(l.cookie, l.type === 'point');
        if (ck.layer >= 0) {
          i32[o + 17] = ck.layer;
          if (l.type === 'spot') {
            flags |= LIGHT_EXT_FLAGS.SPOT_2D;
            if (l.cookieMatrix && l.cookieMatrix.length >= 16) {
              f32.set(l.cookieMatrix, o);
            } else {
              const near = 0.05, far = l.range ?? clamp(Math.sqrt(Math.max(l.intensity, 0.1) / 0.002), 45, 5000);
              const aspect = Array.isArray(l.cookieSize) && l.cookieSize[1] > 0 ? l.cookieSize[0] / l.cookieSize[1] : 1;
              const up = Math.abs(l.dir[1]) > 0.96 ? [0, 0, 1] : [0, 1, 0];
              const v = mat4.lookAt(posRel, [posRel[0] + l.dir[0], posRel[1] + l.dir[1], posRel[2] + l.dir[2]], up);
              const p = perspectiveCookie(clamp(l.outerCone * 2, 0.05, 3.05), aspect, near, far);
              f32.set(mat4.multiply(p, v), o);
              f32[o + 22] = near; f32[o + 23] = far;
            }
          } else if (l.type === 'directional') {
            flags |= LIGHT_EXT_FLAGS.DIR_2D;
            if (l.cookieMatrix && l.cookieMatrix.length >= 16) f32.set(l.cookieMatrix, o);
            else writeDirCookieMat4(f32, o, posRel, l.dir, l.cookieSize ?? 20);
          } else {
            flags |= LIGHT_EXT_FLAGS.POINT_CUBE6;
            if (l.cookieMatrix && l.cookieMatrix.length >= 16) f32.set(l.cookieMatrix, o);
            else writeIdentityMat4(f32, o);
          }
          if (l.cookieRepeat) flags |= LIGHT_EXT_FLAGS.REPEAT;
        }
      }

      if (l.ies != null) {
        const ies = this._resolveIesSlice(l.ies, Boolean(l.useRawCandela));
        if (ies.layer >= 0) {
          i32[o + 18] = ies.layer;
          flags |= LIGHT_EXT_FLAGS.IES;
          // For lights without a 2D/cube cookie matrix, pack exact local IES basis into projMatrix.
          if ((flags & (LIGHT_EXT_FLAGS.SPOT_2D | LIGHT_EXT_FLAGS.DIR_2D | LIGHT_EXT_FLAGS.POINT_CUBE6)) === 0) {
            const basis = buildLocalBasis(l.dir);
            writeRowBasisMat4(f32, o, basis.t, basis.b, basis.d);
          }
        }
      }
      u32[o + 19] = flags >>> 0;
      f32[o + 20] = cookieInt;
      f32[o + 21] = iesScale;
    }

    // Trailing sun entry at index `n` (`arrayLength(&lightExt) - 1`).
    const so = n * LIGHT_EXT_STRIDE_FLOATS;
    writeIdentityMat4(f32, so);
    u32[so + 16] = env?.sunLayerMask == null ? 1 : (env.sunLayerMask >>> 0);
    i32[so + 17] = -1;
    i32[so + 18] = -1;
    u32[so + 19] = 0;
    f32[so + 20] = env?.sunCookieIntensity != null ? Math.max(0, Number(env.sunCookieIntensity)) : 1;
    f32[so + 21] = 1; f32[so + 22] = 0.05; f32[so + 23] = 1000;
    if (env?.sunCookie != null) {
      const ck = this._resolveCookieSlice(env.sunCookie, false);
      if (ck.layer >= 0) {
        i32[so + 17] = ck.layer;
        const sDir = env.sunDir ?? [0.4, 0.8, 0.4];
        writeDirCookieMat4(f32, so, [-ox, -oy, -oz], [-sDir[0], -sDir[1], -sDir[2]], env.sunCookieSize ?? 40);
        u32[so + 19] = LIGHT_EXT_FLAGS.DIR_2D | (env.sunCookieRepeat ? LIGHT_EXT_FLAGS.REPEAT : 0);
      }
    }

    this.device.queue.writeBuffer(this._lightExtBuf, 0, this._lightExtF32, 0, total * LIGHT_EXT_STRIDE_FLOATS);

    // Sync pickLayerMasks from GpuScene (Lane 6A seam `world.getPickLayerMasks()`).
    const pm = typeof world?.getPickLayerMasks === 'function' ? world.getPickLayerMasks() : null;
    if (pm) {
      if (pm.version !== this._pickMaskVer || this._bgDirty) {
        this._pickMaskVer = pm.version;
        this._ensurePickMaskBuf(pm.data);
      }
    } else if (this._pickMaskVer < 0) {
      this._pickMaskVer = 0;
      this._ensurePickMaskBuf(Uint32Array.of(1));
    }

    this.hasActive = true;
    return this.getBindGroup();
  }

  /** Re-upload all cached cookies & IES LUTs onto a recovered GPUDevice after TDR (`runRecover`). */
  rebuild(device, layout) {
    this.device = device;
    this.layout = layout;
    this.disposed = false;
    this._atlas = this._atlasView = this._lightExtBuf = this._pickMaskBuf = this._bindGroup = null;
    this._atlasCapacity = this._lightExtCap = this._pickMaskCap = 0;
    this._pickMaskVer = -1;
    this.sliceCount = 0;
    this._sampler = device.createSampler({
      magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear',
      addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge',
    });
    for (const rec of this._iesCache.values()) rec.slice = -1;
    for (const rec of this._cookieCache.values()) rec.slice = -1;
    this._allocAtlas(1);
    this._ensureLightExtBuf(4);
    this._ensurePickMaskBuf(Uint32Array.of(1));
    this._bgDirty = true;
  }

  getBindGroup() {
    if (this.disposed || !this._atlasView || !this._lightExtBuf || !this._pickMaskBuf) return null;
    if (!this._bindGroup || this._bgDirty) {
      this._bindGroup = this.device.createBindGroup({
        label: 'light-ext-group3',
        layout: this.layout,
        entries: [
          { binding: 0, resource: { buffer: this._lightExtBuf } },
          { binding: 1, resource: { buffer: this._pickMaskBuf } },
          { binding: 2, resource: this._atlasView },
          { binding: 3, resource: this._sampler },
        ],
      });
      this._bgDirty = false;
    }
    return this._bindGroup;
  }

  destroy() {
    if (this.disposed) return;
    this.disposed = true;
    for (const r of [this._atlas, this._lightExtBuf, this._pickMaskBuf]) {
      try { r?.destroy?.(); } catch { /* gone with device */ }
    }
    this._atlas = this._atlasView = this._lightExtBuf = this._pickMaskBuf = this._bindGroup = null;
  }
}
