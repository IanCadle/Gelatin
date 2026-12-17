// Shared CPU field texture sampler & texel loader (`src/field/index.mjs` + `src/viewer/software.mjs`).
import { clamp, srgbToLinear } from '../core/index.mjs';

const LINEAR = /* @__PURE__ */ Float32Array.from({ length: 256 }, (_, i) => srgbToLinear(i / 255));
const DEF_TEXEL = [0.5, 0.5, 0.5, 1];

export const wrappedCoord = (v, size, mode) => {
  const t = mode === 1 ? clamp(v, 0, 1) : mode === 2 ? 1 - Math.abs(v - 2 * Math.floor(v / 2) - 1) : v - Math.floor(v);
  return Math.min(size - 1, Math.floor(t * size));
};

function readTexel4(d, at, srgb) {
  if (d instanceof Float32Array || d instanceof Float64Array) return [d[at] ?? 0, d[at + 1] ?? 0, d[at + 2] ?? 0, d[at + 3] ?? 1];
  const r = d[at] ?? 0, g = d[at + 1] ?? 0, b = d[at + 2] ?? 0, a = d[at + 3] ?? 255;
  return [srgb ? LINEAR[r] : r / 255, srgb ? LINEAR[g] : g / 255, srgb ? LINEAR[b] : b / 255, a / 255];
}

function boxAvg(d, w, h, zOff, x0, y0, sx, sy, srgb, depth = 1, z0 = 0, sz = 1) {
  const dxS = Math.max(1, sx >> (sz > 1 ? 2 : 3)), dyS = Math.max(1, sy >> (sz > 1 ? 2 : 3)), dzS = Math.max(1, sz >> 2);
  let r = 0, g = 0, b = 0, a = 0, n = 0;
  for (let dz = 0; dz < sz; dz += dzS) {
    const zBase = sz > 1 ? Math.min(depth - 1, z0 + dz) * w * h : zOff;
    for (let dy = 0; dy < sy; dy += dyS) {
      const row = zBase + Math.min(h - 1, y0 + dy) * w;
      for (let dx = 0; dx < sx; dx += dxS) {
        const c = readTexel4(d, (row + Math.min(w - 1, x0 + dx)) * 4, srgb);
        r += c[0]; g += c[1]; b += c[2]; a += c[3]; n++;
      }
    }
  }
  const k = n ? 1 / n : 1;
  return [r * k, g * k, b * k, a * k];
}

export const getCpuTexSrc = (t) => (t && typeof t === 'object'
  ? (t.rgba || t.data || t.faces ? t : (t.source?.rgba || t.source?.data || t.source?.faces ? t.source : null))
  : null);

function resolveCpuFieldTex(texMap, name) {
  const t = texMap?.[name], s = getCpuTexSrc(t);
  const w = s ? s.width | 0 : 0, h = s ? s.height | 0 : 0;
  return w > 0 && h > 0 ? { t, s, w, h, srgb: Boolean(t.srgb ?? s.srgb), dim: t?.dimension ?? s?.dimension ?? (s.faces ? 'cube' : '2d'), d: s.rgba ?? s.data } : null;
}

const texDepth = (s, d, w, h) => Math.max(1, (s.depth ?? s.layers ?? s.depthOrArrayLayers ?? Math.floor(d.length / (w * h * 4))) | 0);

const blendLod = (fn, lod) => {
  const raw = Number.isFinite(lod) && lod > 0 ? lod : 0, lv0 = Math.floor(raw), f = raw - lv0, c0 = fn(lv0);
  if (f <= 1e-4) return c0;
  const c1 = fn(lv0 + 1);
  return [c0[0] + (c1[0] - c0[0]) * f, c0[1] + (c1[1] - c0[1]) * f, c0[2] + (c1[2] - c0[2]) * f, c0[3] + (c1[3] - c0[3]) * f];
};

function sampleMip2d(d, w, h, zOff, px, py, lv, srgb, mips = null, u = 0, v = 0, ws = 0, wt = 0) {
  if (lv <= 0) return readTexel4(d, (zOff + py * w + px) * 4, srgb);
  const mip = mips?.[lv], md = mip?.rgba ?? mip?.data ?? mip;
  if (md?.length) {
    const mw = (mip.width ?? Math.max(1, w >> lv)) | 0, mh = (mip.height ?? Math.max(1, h >> lv)) | 0;
    if (mw > 0 && mh > 0) return readTexel4(md, (wrappedCoord(v, mh, wt) * mw + wrappedCoord(u, mw, ws)) * 4, srgb);
  }
  const st = 1 << Math.min(lv, 12), sx = Math.min(st, w), sy = Math.min(st, h);
  return boxAvg(d, w, h, zOff, Math.min(w - sx, Math.floor(px / st) * st), Math.min(h - sy, Math.floor(py / st) * st), sx, sy, srgb);
}

export function sampleCpuFieldTex(texMap, name, u, v, lOrW = 0, lod = 0) {
  const info = resolveCpuFieldTex(texMap, name);
  if (!info) return DEF_TEXEL;
  const { t, s, w, h, srgb, dim, d } = info, mips = s.mips ?? t.mips ?? null;
  if (dim === 'cube') {
    const dx = u ?? 0, dy = v ?? 0, dz = lOrW ?? 0, ax = Math.abs(dx), ay = Math.abs(dy), az = Math.abs(dz);
    let face, ma, sc, tc;
    if (ax >= ay && ax >= az) { ma = ax; tc = -dy; if (dx >= 0) { face = 0; sc = -dz; } else { face = 1; sc = dz; } }
    else if (ay >= ax && ay >= az) { ma = ay; sc = dx; if (dy >= 0) { face = 2; tc = dz; } else { face = 3; tc = -dz; } }
    else { ma = az; tc = -dy; if (dz >= 0) { face = 4; sc = dx; } else { face = 5; sc = -dx; } }
    const inv = ma > 1e-12 ? 0.5 / ma : 0, px = wrappedCoord(0.5 + sc * inv, w, 1), py = wrappedCoord(0.5 + tc * inv, h, 1);
    const fb = Array.isArray(s.faces) && s.faces[face] ? (s.faces[face]?.rgba ?? s.faces[face]?.data ?? s.faces[face]) : null;
    const buf = fb?.length ? fb : d, zOff = fb?.length ? 0 : face * w * h;
    return buf?.length ? blendLod((lv) => sampleMip2d(buf, w, h, zOff, px, py, lv, srgb), lod) : DEF_TEXEL;
  }
  if (!d?.length) return DEF_TEXEL;
  const ws = t.wrapS ?? 0, wt = t.wrapT ?? 0, px = wrappedCoord(u ?? 0, w, ws), py = wrappedCoord(v ?? 0, h, wt);
  if (dim === '2d-array') {
    const zOff = clamp(Math.round(lOrW ?? 0), 0, texDepth(s, d, w, h) - 1) * w * h;
    return blendLod((lv) => sampleMip2d(d, w, h, zOff, px, py, lv, srgb), lod);
  }
  if (dim === '3d') {
    const depth = texDepth(s, d, w, h), pz = wrappedCoord(lOrW ?? 0, depth, t.wrapR ?? ws);
    return blendLod((lv) => {
      if (lv <= 0) return readTexel4(d, ((pz * h + py) * w + px) * 4, srgb);
      const st = 1 << Math.min(lv, 12), sx = Math.min(st, w), sy = Math.min(st, h), sz = Math.min(st, depth);
      return boxAvg(d, w, h, 0, Math.min(w - sx, Math.floor(px / st) * st), Math.min(h - sy, Math.floor(py / st) * st), sx, sy, srgb, depth, Math.min(depth - sz, Math.floor(pz / st) * st), sz);
    }, lod);
  }
  return blendLod((lv) => sampleMip2d(d, w, h, 0, px, py, lv, srgb, mips, u ?? 0, v ?? 0, ws, wt), lod);
}

export function loadCpuFieldTex(texMap, name, x, y, zOrLayer = 0, level = 0) {
  const info = resolveCpuFieldTex(texMap, name);
  if (!info || !info.d?.length) return DEF_TEXEL;
  const { t, s, w, h, srgb, dim, d } = info, lv = Math.max(0, Math.trunc(Number.isFinite(level) ? level : 0));
  const mw = Math.max(1, w >> lv), mh = Math.max(1, h >> lv), ix = clamp(Math.trunc(x ?? 0), 0, mw - 1), iy = clamp(Math.trunc(y ?? 0), 0, mh - 1);
  const st = 1 << Math.min(lv, 12), x0 = Math.min(w - 1, ix * st), y0 = Math.min(h - 1, iy * st);
  if (dim === '2d-array') {
    const zOff = clamp(Math.trunc(zOrLayer ?? 0), 0, texDepth(s, d, w, h) - 1) * w * h;
    return lv === 0 ? readTexel4(d, (zOff + iy * w + ix) * 4, srgb) : boxAvg(d, w, h, zOff, x0, y0, Math.min(st, w - x0), Math.min(st, h - y0), srgb);
  }
  if (dim === '3d') {
    const depth = texDepth(s, d, w, h), iz = clamp(Math.trunc(zOrLayer ?? 0), 0, Math.max(1, depth >> lv) - 1), z0 = Math.min(depth - 1, iz * st);
    return lv === 0 ? readTexel4(d, ((iz * h + iy) * w + ix) * 4, srgb) : boxAvg(d, w, h, 0, x0, y0, Math.min(st, w - x0), Math.min(st, h - y0), srgb, depth, z0, Math.min(st, depth - z0));
  }
  const mip = lv > 0 ? (s.mips ?? t.mips)?.[lv] : null, md = mip?.rgba ?? mip?.data ?? mip;
  if (md?.length) {
    const rw = (mip.width ?? mw) | 0, rh = (mip.height ?? mh) | 0;
    if (rw > 0 && rh > 0) return readTexel4(md, (clamp(iy, 0, rh - 1) * rw + clamp(ix, 0, rw - 1)) * 4, srgb);
  }
  return lv === 0 ? readTexel4(d, (iy * w + ix) * 4, srgb) : boxAvg(d, w, h, 0, x0, y0, Math.min(st, w - x0), Math.min(st, h - y0), srgb);
}

export function createCpuTextureSamplers(extTex) {
  if (!extTex || !Object.values(extTex).some(getCpuTexSrc)) return null;
  return {
    sampleTexture: (name, u, v, w = 0, lod = 0) => sampleCpuFieldTex(extTex, name, u, v, w, lod),
    loadTexture: (name, ix, iy, z = 0, level = 0) => loadCpuFieldTex(extTex, name, ix, iy, z, level),
  };
}
